from tagger import *
from scipy.optimize import linear_sum_assignment
from functools import partial
import math

SIMPLE=("native","height","overlap","amount","pitch","pooled","incoming","pitch_pooled")
MODES={"height":"one_to_one_height","overlap":"one_to_one_overlap","amount":"amount_anchor","pooled":"pooled_offsets","incoming":"layout_offsets"}
ANCHORS=("sub_amount","program_start_date","program_end_date")
def py(v):return center(v["box"])[1]
def anchor(row):
    return next(((k,row[k]) for k in ANCHORS if k in row and row[k].get("box")),None)
def median_pitch(ys):
    gaps=np.diff(sorted(set(ys)));gaps=gaps[gaps>1]
    return float(np.median(gaps)) if len(gaps) else 0
@lru_cache(maxsize=20)
def prior(mask):
    d=defaultdict(list)
    for i in group_ids(AD_FIT,tuple(map(int,mask))):
        pages=defaultdict(list)
        for row in gold(i)["rows"]:
            a=anchor(row)
            if a:pages[a[1]["page"]].append((row,a))
        for records in pages.values():
            pitch=median_pitch([py(a[1])*1000 for _,a in records])
            if not pitch:continue
            for row,(ak,av) in records:
                for k,v in row.items():
                    if k!=ak and v["page"]==av["page"] and v.get("box"):
                        d[k,ak].append(1000*(py(v)-py(av))/pitch)
    return {k:float(np.median(v)) for k,v in d.items()}
def corrected(p,mask,mode,pseudo=4,seed=17):
    # Match only within target blocks. Each field's original value can be consumed once.
    out=p.copy();rows=table(p);pages=defaultdict(list)
    for n,row in rows.items():
        a=anchor(row)
        if a:pages[a[1]["page"]].append((n,a))
    active=0;eligible=0;pr=prior(mask)
    for page,entries in pages.items():
        entries.sort(key=lambda e:(py(e[1][1]),e[0]))
        pitch=median_pitch([py(a[1]) for _,a in entries])
        if pitch<=0:continue
        for k in ROW:
            if k=="sub_amount":continue
            for parity in (0,1):
                target=[(n,ak,av) for n,(ak,av) in entries[parity::2] if ak!=k]
                used=[(n,rows[n][k]) for n,_,_ in target if k in rows[n] and rows[n][k].get("box") and rows[n][k]["page"]==page]
                if not used or not target:continue
                eligible+=1
                by=defaultdict(list)
                for n,(ak,av) in entries[1-parity::2]:
                    v=rows[n].get(k)
                    if ak!=k and v and v.get("box") and v["page"]==page and min(av["conf"],v["conf"])>=.8:
                        by[ak].append((py(v),py(av)))
                offsets={}
                for ak in set(a for _,a,_ in target):
                    mu=pr.get((k,ak),0.);pairs=by[ak]
                    if mode in ("pitch","pitch_pooled"):
                        offsets[ak]=0. if mode=="pitch" else mu
                    elif len(pairs)>=3:
                        v,a=np.asarray(pairs).T
                        if mode=="shuffled":a=np.random.default_rng(seed+len(a)).permutation(a)
                        zs=(v-a)/pitch;m=np.median(zs)
                        if np.median(np.abs(zs-m))<=.5:
                            offsets[ak]=float(m if mode=="local" else (len(zs)*m+pseudo*mu)/(len(zs)+pseudo))
                # Lock owners with no eligible target rule and exclude those rows from reassignment.
                available={n for n,ak,_ in target if ak in offsets}
                used=[u for u in used if u[0] in available]
                target=[r for r in target if r[0] in available]
                if not used:continue
                active+=1
                owners=np.asarray([n for n,_ in used])
                ys=np.asarray([py(v) for _,v in used])[:,None]
                cost=np.abs((ys-np.asarray([py(av) for _,_,av in target]))/pitch-
                            np.asarray([offsets[ak] for _,ak,_ in target]))+.20*(owners[:,None]!=np.asarray([x[0] for x in target]))
                aa,bb=linear_sum_assignment(cost)
                for n,_ in used:out[f"{n}:{k}"]=val(page=page)
                for x,y in zip(aa,bb):out[f"{target[y][0]}:{k}"]=used[x][1]
    assert signature(p)==signature(out)
    return out,dict(updated_blocks=active,eligible_blocks=eligible)
def simple(p,mask,i,kind):
    if kind=="native":return p
    if kind.startswith("pitch"):return corrected(p,mask,kind)[0]
    layout,offsets=incoming(mask,i)
    return regroup(p,layout,offsets,MODES[kind])
def calc_subset(args):
    mask,folds=args
    path=ROOT/"results"/("rows_candidates_"+mask+".json")
    if path.exists():return
    records=[]
    for i in group_ids(AD_FIT,folds):
        src=cached_base(mask,i);sc=scorer(i);basic_scores={};props={}
        for kind in SIMPLE:
            p=simple(src,mask,i,kind);assert signature(src)==signature(p)
            basic_scores[kind]=sc.score(p)
            # Cache only unique base row structures for this document.
            sig=tuple(sorted((sid,v["text"],tuple(v.get("words") or [])) for sid,v in p.items() if v["text"]))
            if sig not in props:
                measures={}
                for lam in (2,4,8):
                    alt,info=corrected(p,mask,"shrink",lam)
                    measures[str(lam)]=(sc.score(alt),info)
                for m in ("local","shuffled"):
                    alt,info=corrected(p,mask,m);measures[m]=(sc.score(alt),info)
                props[sig]=measures
            basic_scores[kind]["proposals"]=props[sig]
        records.append(dict(id=i,fold=fold(i),scores=basic_scores))
    save(path,records)
def select(items):
    def cost(k):return np.mean([r["scores"][k]["loss"] for r in items])
    best=min(SIMPLE,key=cost)
    lam=min(("2","4","8"),key=lambda a:np.mean([r["scores"][best]["proposals"][a][0]["loss"] for r in items]))
    return best,lam
def run():
    start=clock()
    jobs=[(mid(x),set(FOLDS)-set(x)) for n in (3,2) for x in itertools.combinations(FOLDS,n)]
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(calc_subset,jobs))
    out=[];choices={}
    for f in FOLDS:
        outer=set(FOLDS)-{f};inside=[]
        for j in outer:
            inside.extend(r for r in jread(ROOT/"results"/("rows_candidates_"+mid(outer-{j})+".json")) if r["fold"]==j)
        k,l=select(inside);choices[str(f)]=[k,l]
        for r in jread(ROOT/"results"/("rows_candidates_"+mid(outer)+".json")):
            x=r["scores"][k];out.append(dict(id=r["id"],fold=f,control=k,pseudo=l,base=x["loss"],
                    alt=x["proposals"][l][0]["loss"],control_rows=x["perfect_rows"],alt_rows=x["proposals"][l][0]["perfect_rows"],
                    gold_rows=x["gold_rows"],**x["proposals"][l][1]))
    all_oof=[v for f in FOLDS for v in jread(ROOT/"results"/("rows_candidates_"+mid(set(FOLDS)-{f})+".json"))]
    chosen,lam=select(all_oof)
    stream(ROOT/"results/rows_oof.jsonl",out)
    save(ROOT/"results/rows_summary.json",dict(fold_choices=choices,chosen=chosen,pseudo=lam,documents=len(out),base=float(np.mean([r["base"] for r in out])),method=float(np.mean([r["alt"] for r in out])),active_docs=sum(r["updated_blocks"]>0 for r in out),wall_seconds=clock()-start))
    print("row OOF done",chosen,lam,flush=True)
if __name__=="__main__":run()
