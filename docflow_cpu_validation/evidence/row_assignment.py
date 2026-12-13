"""Page-local, field-preserving row reassignment. Coordinates use the frozen 0..1000 convention."""
from common import *
from fields import center, val, match, weight
import itertools
from collections import defaultdict, Counter
from statistics import median
import numpy as np
from scipy.optimize import linear_sum_assignment

COLUMNS=("program_start_date","program_end_date","program_desc","channel")
MODES=("greedy_height","one_to_one_height","one_to_one_overlap","pooled_offsets","layout_offsets","amount_anchor")
def estimate():
    samples=defaultdict(list)
    for i,m in REGISTRY.items():
        if m["corpus"]!=AD or m["role"]!="fit": continue
        for row in fit_gold(i)["rows"]:
            for a,b in itertools.permutations(row,2):
                if row[a]["page"]!=row[b]["page"]: continue
                off=1000*(center(row[a]["box"])[1]-center(row[b]["box"])[1])
                for t in ("*",m["template"]): samples[t,a,b].append(off)
    return {"|".join(k):{"median":float(median(v)),"n":len(v)} for k,v in sorted(samples.items()) if len(v)>=10}
def table(p):
    rows={}
    for sid,v in p.items():
        n,key=sid.split(":",1); n=int(n)
        if n>=0 and v["text"].strip(): rows.setdefault(n,{})[key]=v
    return rows
def regroup(p, template, model, mode):
    result=p.copy()
    for key in COLUMNS:
        rows=table(result)
        pages=sorted({v["page"] for row in rows.values() for v in row.values() if v.get("box")})
        for page in pages:
            targets=[n for n,row in rows.items() if any(v["page"]==page and v.get("box") for v in row.values())]
            owners=[n for n in targets if key in rows[n] and rows[n][key]["page"]==page and rows[n][key].get("box")]
            if not owners: continue
            # Every owner vacates its own slot. Other destinations must still
            # be empty in the live result, even after earlier pages moved cells.
            vacated=set(owners)
            targets=[n for n in targets if n in vacated or
                     not result.get(f"{n}:{key}",{}).get("text","").strip()]
            values=[rows[n][key] for n in owners]
            bounds=np.array([v["box"] for v in values],float)
            ys=(bounds[:,1]+bounds[:,3])/2
            costs=np.zeros((len(owners),len(targets)))
            src=np.asarray(owners)
            for j,target in enumerate(targets):
                refs=[(f,v) for f,v in rows[target].items() if f!=key and v.get("box") and v["page"]==page]
                if mode=="amount_anchor" and any(f=="sub_amount" for f,_ in refs):
                    refs=[(f,v) for f,v in refs if f=="sub_amount"]
                if not refs:
                    costs[:,j]=np.where(src==target,9.,10000.)
                else:
                    deltas=[]
                    for f,v in refs:
                        box=v["box"]; y=(box[1]+box[3])/2; off=0.
                        if mode in ("pooled_offsets","layout_offsets","amount_anchor"):
                            param=model.get(f"*|{key}|{f}",{}).get("median",0.)
                            off=model.get(f"{template}|{key}|{f}",{}).get("median",param) if mode=="layout_offsets" else param
                        if mode=="one_to_one_overlap":
                            overlap=np.maximum(0.,np.minimum(bounds[:,3],box[3])-np.maximum(bounds[:,1],box[1]))
                            h=np.maximum(1.,np.minimum(bounds[:,3]-bounds[:,1],box[3]-box[1]))
                            # Vertical overlap normalized by the shorter box; center distance breaks ties.
                            deltas.append(20*(1-overlap/h)+.25*np.abs(ys-y))
                        else: deltas.append(np.abs(ys-y-off))
                    costs[:,j]=np.median(np.stack(deltas),axis=0)
                costs[:,j]+=(src!=target)*5
            if mode=="greedy_height":
                edges=sorted((costs[a,b],a,b) for a in range(len(owners)) for b in range(len(targets)))
                used_a=set();used_b=set();pairs=[]
                for _,a,b in edges:
                    if a not in used_a and b not in used_b:
                        pairs.append((a,b));used_a.add(a);used_b.add(b)
                        if len(pairs)==len(owners):break
            else:
                aa,bb=linear_sum_assignment(costs);pairs=zip(aa,bb)
            for n in owners:result[f"{n}:{key}"]=val(page=page)
            for a,b in pairs: result[f"{targets[b]}:{key}"]=values[a]
    return result
def signature(p):
    return (sorted((k,json.dumps(v,sort_keys=True,ensure_ascii=False)) for k,v in p.items() if int(k.split(":")[0])<0),
        sorted((sid.split(":",1)[1],json.dumps(v,sort_keys=True,ensure_ascii=False)) for sid,v in p.items() if int(sid.split(":")[0])>=0 and v["text"].strip()))
class RowScorer:
    """Vectorize the original weighted edit costs, keeping gold/pred row order and its assignment tie rule."""
    def __init__(self,gold):
        self.g=gold
        self.matched={}
    def score(self,p):
        gr=self.g["rows"]; pr=[v for _,v in sorted(table(p).items())]
        ng,nr=len(gr),len(pr); n=max(ng,nr)
        scalar={}
        for sid,v in p.items():
            k=sid.split(":",1)[1]
            if sid.startswith("-1:") and v["text"].strip(): scalar[k]=v["text"].strip()
        err=0
        for k in set(scalar)|set(self.g["single"]):
            truth=self.g["single"].get(k,[]); txt=scalar.get(k,"")
            err+=weight(k)*int(bool(txt)!=bool(truth) or (bool(truth) and not match(k,txt,truth,AD)))
        mass=sum(weight(k) for k,vs in self.g["single"].items() if vs)+sum(weight(k) for r in gr for k in r)
        matrices={}
        if n:
            for k in ROW:
                gs=[r[k]["text"] if k in r else None for r in gr]+[None]*(n-ng)
                ps=[r[k]["text"].strip() if k in r else None for r in pr]+[None]*(n-nr)
                gu=list(dict.fromkeys(gs));pu=list(dict.fromkeys(ps))
                gi={v:j for j,v in enumerate(gu)};pi={v:j for j,v in enumerate(pu)}
                cost=np.zeros((len(gu),len(pu)),dtype=np.int16)
                for j,g in enumerate(gu):
                    for z,t in enumerate(pu):
                        if g is None or t is None: bad=(g is not None or t is not None)
                        else:
                            v=(k,t,g)
                            if v not in self.matched:self.matched[v]=match(k,t,[{"text":g}],AD)
                            bad=not self.matched[v]
                        cost[j,z]=weight(k)*int(bad)
                matrices[k]=cost[np.ix_([gi[v] for v in gs],[pi[v] for v in ps])]
            mat=sum(matrices.values()); a,b=linear_sum_assignment(mat)
            costs={k:int(v[a,b].sum()) for k,v in matrices.items()}
            exact=int(np.sum((a<ng)&(b<nr)&(mat[a,b]==0)))
        else: costs={k:0 for k in ROW};exact=0
        err+=sum(costs.values())
        return {"loss":err/max(1,mass),"weighted_errors":err,"gold_mass":mass,"perfect_rows":exact,"gold_rows":ng,"pred_rows":nr,"field_row_errors":costs}
