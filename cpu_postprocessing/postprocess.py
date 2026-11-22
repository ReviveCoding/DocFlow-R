"""CPU-only document postprocessing. Only developmental supervision can be loaded."""
import os,sys,hashlib,json,itertools,zipfile
from pathlib import Path
from collections import Counter,defaultdict
for setting in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[setting]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
outdir=Path(__file__).resolve().parent
root=outdir.parent
sys.path.insert(0,str(root/"src"))
from data import AD,REG,ROW,load_document,load_labels,norm
from fields import slots,center,doc_score,weight,match,val
from statistics_report import official
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import RandomForestRegressor
archive=zipfile.ZipFile(root/"deliverables/DocFlow_R_Final_Execution_Evidence.zip")
def packed(path):
    return json.loads(archive.read(path))
registry=packed("store/registry.json")
freeze=packed("results/finish_freeze.json")
for path in ("fields.py","data.py","statistics_report.py","vrdu/benchmark_utils.py","vrdu/match_utils.py"):
    assert hashlib.sha256((root/"src"/path).read_bytes()).hexdigest()==freeze["code_sha256"][path], path
def ids_for(c,role):
    assert role in ("dev","fit","refresh","calibration")
    return sorted(i for i,m in registry.items() if m["role"]==role and m["corpus"]==c)
def prediction(c,seed,arm,i):
    assert registry[i]["role"] in ("dev","fit","refresh","calibration")
    return packed(f"results/predictions/{c}-{seed}-{arm}/{i}.json")
def consensus(preds):
    assert all(set(p)==set(preds[0]) for p in preds)
    result={}
    for sid in preds[0]:
        candidates=[p[sid] for p in preds]
        counts=Counter(norm(v["text"]) for v in candidates)
        result[sid]=max(candidates,key=lambda v:(counts[norm(v["text"])],v["conf"]))
    return result
def row_values(p):
    rows=defaultdict(dict)
    for sid,v in p.items():
        index,key=sid.split(":",1)
        if int(index)>=0 and v["text"].strip():
            rows[int(index)][key]=v
    return rows
def row_features(rows,doc):
    centers={}
    for idx,row in rows.items():
        vals=[v for v in row.values() if v.get("box")]
        ys=[center(v["box"])[1] for v in vals]
        centers[idx]=(vals[0]["page"] if vals else 0,float(np.median(ys)) if vals else 0,max(ys)-min(ys) if ys else 0)
    out={}
    for idx,row in rows.items():
        pg,mid,span=centers[idx]
        others=[abs(mid-y) for j,(p,y,s) in centers.items() if j!=idx and pg==p]
        f=[len(row),len(doc["pages"]),len(rows),pg,mid/1000,span/1000,min(others,default=1000)/1000]
        for key in ROW:
            v=row.get(key,{})
            b=v.get("box")
            f.extend([int(bool(v)),v.get("conf",0),len(v.get("words",[])),center(b)[0]/1000 if b else -1,(center(b)[1]-mid)/1000 if b else 0])
        out[idx]=f
    return out
def optimal_cost(mat,gm,pm):
    ng,nr=mat.shape
    n=max(ng,nr)
    if not n: return 0
    cost=np.zeros((n,n),dtype=int)
    cost[:ng,:nr]=mat
    if nr<ng:cost[:ng,nr:]=gm[:,None]
    if ng<nr:cost[ng:,:nr]=pm[None,:]
    a,b=linear_sum_assignment(cost)
    return int(cost[a,b].sum())
def deletion_gains(gold,rows):
    items=list(rows.items())
    gs=gold["rows"]
    mat=np.zeros((len(gs),len(items)),dtype=int)
    gm=np.array([sum(weight(k) for k in r) for r in gs],dtype=int)
    pm=np.array([sum(weight(k) for k in r) for _,r in items],dtype=int)
    for col,(_,p) in enumerate(items):
        for j,g in enumerate(gs):
            mat[j,col]=sum(weight(k) for k in g.keys()|p.keys() if k not in g or k not in p or not match(k,p[k]["text"],[g[k]],AD))
    current=optimal_cost(mat,gm,pm)
    return [(rid,current-optimal_cost(np.delete(mat,j,axis=1),gm,np.delete(pm,j))) for j,(rid,_) in enumerate(items)]
def fit_decoder():
    xs,ys=[],[]
    offsets=defaultdict(list)
    for i in ids_for(AD,"fit"):
        doc=load_document(i)
        gold=load_labels(i,"fit")
        folds=[a for a in ("oof0","oof1","oof2") if f"results/predictions/{AD}-17-{a}/{i}.json" in archive.NameToInfo]
        assert len(folds)==1
        rows=row_values(prediction(AD,17,folds[0],i))
        feature=row_features(rows,doc)
        for idx,gain in deletion_gains(gold,rows):
            xs.append(feature[idx])
            ys.append(gain)
        for row in gold["rows"]:
            for k,j in itertools.permutations(row,2):
                cv,ref=row[k],row[j]
                if cv["page"]!=ref["page"]:continue
                d=1000*(center(cv["box"])[1]-center(ref["box"])[1])
                for t in ("*",registry[i]["template"]):offsets[t,k,j].append(d)
    model=RandomForestRegressor(n_estimators=100,min_samples_leaf=10,max_features=.8,n_jobs=1,random_state=17).fit(xs,ys)
    stats={k:float(np.median(v)) for k,v in offsets.items() if len(v)>=10}
    return model,stats,dict(n_rows=len(ys),positive=sum(x>0 for x in ys),zero=sum(x==0 for x in ys),negative=sum(x<0 for x in ys))
def prune(p,doc,model):
    rows=row_values(p)
    if not rows:return p
    fs=row_features(rows,doc)
    values=model.predict([v for v in fs.values()])
    result=p.copy()
    for idx,gain in zip(fs,values):
        if gain>0.5:
            for k,v in rows[idx].items():result[f"{idx}:{k}"]=val(page=v["page"])
    return result
def regroup(p,template,stats):
    result=p.copy()
    for key in ("program_start_date","program_end_date","program_desc","channel"):
        orig=row_values(result)
        for page in sorted({v["page"] for row in orig.values() for v in row.values() if v.get("box")}):
            owners={n:row[key] for n,row in orig.items() if key in row and row[key].get("box") and row[key]["page"]==page}
            if not owners:continue
            targets=[n for n,row in orig.items() if any(v["page"]==page and v.get("box") for v in row.values())]
            sources=list(owners)
            costs=np.zeros((len(sources),len(targets)))
            for j,n in enumerate(sources):
                y=center(owners[n]["box"])[1]
                for b,m in enumerate(targets):
                    refs=[abs(y-center(v["box"])[1]-stats.get((template,key,f),stats.get(("*",key,f),0))) for f,v in orig[m].items() if f!=key and v["page"]==page and v.get("box")]
                    d=float(np.median(refs)) if refs else (9 if m==n else 10000)
                    costs[j,b]=d+(5 if m!=n else 0)
            js,bs=linear_sum_assignment(costs)
            for n,v in owners.items():result[f"{n}:{key}"]=val(page=page)
            for j,b in zip(js,bs):result[f"{targets[b]}:{key}"]=owners[sources[j]]
    return result
