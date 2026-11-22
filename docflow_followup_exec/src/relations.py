"""Auxiliary field / cell-pair / complete-row annotation price sensitivity, with real VRDU labels."""
from labels import *
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from collections import defaultdict
from prepare import material
from data import flatten_gold
import gzip,re

def vault():
    path=ROOT/"cache/relation_oracle";path.mkdir(exist_ok=True)
    need={REGISTRY[i]["name"]:i for i in POOL if not (path/(i+".json")).exists()}
    if not need:return
    with gzip.open(OLD/"work/inputs"/AD/"dataset.jsonl.gz","rt",encoding="utf8") as f:
        for line in f:
            h=re.search(r'"filename"\s*:\s*"([^"]+)"',line)
            if not h or h[1] not in need:continue
            i=need.pop(h[1]);r=json.loads(line);gg=flatten_gold(r["annotations"],material(r,AD))
            save(path/(i+".json"),[{k:[v["page"],v["words"]] for k,v in row.items()} for row in gg["rows"]])
    assert not need
@lru_cache(maxsize=200)
def row_of(i):
    rr=jread(ROOT/"cache/relation_oracle"/(i+".json")) if i in POOL else [{k:[v["page"],v["words"]] for k,v in ro.items()} for ro in gold(i)["rows"]]
    lookup={}
    for j,row in enumerate(rr):
        for k,(page,ids) in row.items():
            for q in ids:lookup.setdefault((k,page,q),[]).append(j)
    return lookup
def truth(i,k,v):
    if not v.get("words"):return None
    tally=Counter(r for j in v["words"] for r in row_of(i).get((k,v["page"],j),[]))
    if not tally:return None
    best=tally.most_common()
    if best[0][1]/len(v["words"])<.5 or (len(best)>1 and best[0][1]==best[1][1]):return None
    return best[0][0]
@lru_cache(maxsize=450)
def pairs(mask,i):
    p=ctx(mask,i)[0];t=table(p);anchors={}
    for row,fields in t.items():
        for k in ("sub_amount","program_start_date","program_end_date","channel","program_desc"):
            if k in fields and fields[k].get("box"):
                anchors[row]=(k,fields[k]);break
    pairs=[];features=[]
    for n,row in t.items():
        for k,v in row.items():
            if k not in ROW or not v.get("box") or anchors.get(n,(None,))[0]==k:continue
            x,y=center(v["box"]); near=[]
            for m,(ak,av) in anchors.items():
                if av["page"]!=v["page"] or ak==k:continue
                dx,dy=center(av["box"]);gap=y-dy
                if abs(gap)>45 and m!=n:continue
                near.append((abs(gap),m,ak,av,dx,dy))
            for _,m,ak,av,dx,dy in sorted(near)[:4]:
                gap=y-dy
                vv=[1.,gap/25,abs(gap)/25,(x-dx)/500,min(v["conf"],av["conf"]),float(m==n),
                    *[float(k==q) for q in ROW],*[float(ak==q) for q in ROW]]
                features.append(vv);pairs.append((n,k,m,ak))
    return pairs,np.asarray(features,dtype=float).reshape(-1,16)
def relation(i,p,pair):
    n,k,m,ak=pair;t1=truth(i,k,p[f"{n}:{k}"]);t2=truth(i,ak,p[f"{m}:{ak}"])
    return None if t1 is None or t2 is None else int(t1==t2)
def apply_relation(mask,i,beta,theta):
    pp=ctx(mask,i)[0];remove=set(s for k in ROW for s in dropped(mask,i,k,theta[k]))
    p={s:v for s,v in pp.items() if s not in remove};pairs0,X=pairs(mask,i)
    if len(X)==0:return p
    prob=expit(X@beta);by=defaultdict(list)
    for idx,(n,k,m,ak) in enumerate(pairs0):
        if f"{n}:{k}" in p and f"{m}:{ak}" in p:by[k,pp[f"{n}:{k}"]["page"]].append((n,m,prob[idx]))
    out=p.copy()
    for (key,page),edges in by.items():
        owners=sorted({n for n,m,y in edges});available=set(owners)
        # A non-moving anchor with this same field cannot be displaced.
        cols=sorted({m for n,m,y in edges if f"{m}:{key}" not in p or m in available}|available)
        ai={a:j for j,a in enumerate(owners)};aj={a:j for j,a in enumerate(cols)};mat=np.full((len(owners),len(cols)),1000.)
        for n in owners:mat[ai[n],aj[n]]=-.50
        for n,m,q in edges:
            if m in aj:mat[ai[n],aj[m]]=min(mat[ai[n],aj[m]],-q)
        ii,jj=linear_sum_assignment(mat)
        for n in owners:out.pop(f"{n}:{key}",None)
        for a,b in zip(ii,jj):out[f"{cols[b]}:{key}"]=p[f"{owners[a]}:{key}"]
    assert signature(p)==signature(out)
    return out
def fit_root(mask):
    X=[];Y=[]
    for i in group_ids(AD_FIT,tuple(map(int,mask))):
        pp=ctx(mask,i)[0];pairs0,F=pairs(mask,i)
        for idx,pair in enumerate(pairs0):
            y=relation(i,pp,pair)
            if y is not None:X.append(F[idx]);Y.append(y)
    m=LogisticRegression(C=1.,fit_intercept=False,max_iter=200).fit(X,Y)
    return m.coef_[0],len(Y)
def unit_pool(mask,ids,beta,seed,arm):
    order=[]
    for i in ids:
        pp=ctx(mask,i)[0];pair,F=pairs(mask,i)
        if not len(F):continue
        prob=expit(F@beta)
        if arm=="pair":order.extend((abs(prob[j]-.5),stable(seed,i,j),i,j) for j in range(len(F)))
        else:
            by=defaultdict(list)
            for j,(_,_,m,ak) in enumerate(pair):by[(m,ak)].append(j)
            for k,indices in by.items():
                order.append((min(abs(prob[j]-.5) for j in indices),stable(seed,i,k),i,tuple(indices)))
    return sorted(order)
def run_fold(held):
    start=clock();mask=mid(set(FOLDS)-{held});ids=group_ids(POOL,set(FOLDS)-{held});dest=group_ids(AD_FIT,[held])
    beta0,support=fit_root(mask);out=[];ledgers=[];compar=jread(ROOT/"results/label_summary.json")["fold_choices"][str(held)]["comparator"]
    for seed in SEEDS:
        order=rank(mask,ids,seed,compar);field,fcost=fit_budget(mask,order,seed,60)
        for i in dest:
            out.append(dict(id=i,fold=held,seed=seed,arm="field",price=1.,loss=scorer(i).score(apply_relation(mask,i,beta0,field))["loss"]))
        for arm in ("pair","whole_row"):
            units=unit_pool(mask,ids,beta0,seed,arm)
            for price in (.5,1.,2.,4.):
                beta=beta0.copy();log=[]
                for _,_,i,indices in units[:int(60/price)]:
                    qlist,F=pairs(mask,i);pp=ctx(mask,i)[0]
                    if arm=="pair":
                        indices=(indices,);resp=[(j,relation(i,pp,qlist[j])) for j in indices]
                        resolved=resp[0][1] is not None
                    else:
                        # Receive the gold membership of this one anchored row. No other row ID is exposed.
                        _,_,anchor_id,ak=qlist[indices[0]]
                        target=truth(i,ak,pp[f"{anchor_id}:{ak}"]);resolved=target is not None
                        resp=[]
                        if resolved:
                            for j in indices:
                                n,k,_,_=qlist[j];m=truth(i,k,pp[f"{n}:{k}"])
                                resp.append((j,int(m==target) if m is not None else None))
                    valid=[(j,y) for j,y in resp if y is not None]
                    if valid:
                        a=np.stack([F[j] for j,y in valid]);y=np.array([y for j,y in valid])
                        beta+=.10*(a.T@(y-expit(a@beta)))/len(a)
                    log.append(dict(document_id=i,indices=list(indices),resolved=resolved,supervised_relations=len(valid)))
                ledgers.append(dict(fold=held,seed=seed,arm=arm,price=price,attempts=len(log),resolved=sum(x["resolved"] for x in log),valid_pair_supervision=sum(x["supervised_relations"] for x in log),records=log))
                for i in dest:
                    p=apply_relation(mask,i,beta,zero());out.append(dict(id=i,fold=held,seed=seed,arm=arm,price=price,loss=scorer(i).score(p)["loss"]))
    stream(ROOT/"results"/f"relation_data_{held}.jsonl.gz",out);stream(ROOT/"results"/f"relation_queries_{held}.jsonl.gz",ledgers)
    return held,len(out),support,clock()-start
if __name__=="__main__":
    vault()
    with ProcessPoolExecutor(max_workers=2) as p:info=list(p.map(run_fold,FOLDS))
    save(ROOT/"results/relation_summary.json",dict(folds=info,budget=60,prices=[.5,1,2,4],cost_basis="field-equivalent scenarios; no human timer"))
    print(info,flush=True)
