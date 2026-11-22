"""Group-held-out field acquisition on a CPU BIO and field-presence adapter."""
from tagger import *
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.special import expit
from collections import Counter

KPOOL=60
METHODS=("random","raw","calibrated","boundary","diversity","immediate")
CENTERS=np.linspace(-8,8,33)
def stable(*parts):return int(hashlib.sha256("|".join(map(str,parts)).encode()).hexdigest()[:12],16)/16**12
def iid(i,k):return i+"|"+k
@lru_cache(maxsize=2800)
def ctx(mask,i):
    raw=cached_base(mask,i);L=logits(mask,i).astype(float)
    d=doc(i);offsets=np.cumsum([0]+[len(w) for w in d["pages"]]);margins={};data={}
    refs,_=geometry(mask);_,sim,_=choose(landmarks(d),refs)
    for k in ROW:
        idx=[CLASSES.tolist().index(t+":"+k) for t in ("B","I")]
        rest=[j for j,v in enumerate(CLASSES) if j not in idx]
        gap=L[:,idx]-L[:,rest].max(axis=1)[:,None]
        bins=np.clip(np.rint((np.clip(gap,-8,8)+8)*2).astype(int),0,32)
        by=[(sid,v) for sid,v in raw.items() if not sid.startswith("-1:") and sid.split(":")[1]==k and v.get("words")]
        evidence=[]
        for sid,v in by:
            tt=offsets[v["page"]]+np.asarray(v["words"])
            m=gap[tt[0],0] if len(tt)==1 else (gap[tt[0],0]+gap[tt[1:],1].mean())*.5
            evidence.append((sid,float(m),len(tt)))
        count=len(evidence);maxv=float(np.max(gap[:,0])) if len(gap) else -8
        pres=float(np.clip(maxv,-5,5))
        conf=expit([v for sid,v,n in evidence]) if count else np.array([expit(pres)])
        entropy=-np.mean(conf*np.log(conf+1e-9)+(1-conf)*np.log(1-conf+1e-9))
        ft=[*map(float,[k==col for col in ROW]), min(15,np.log1p(len(L))),np.log1p(count),
            float(entropy),float(np.mean(conf)),float(np.min(conf)),float(np.std(conf)),pres/5,
            float(sim),np.mean([v[2] for v in evidence]) if count else 0.,weight(k)]
        X=np.asarray(ft,dtype=float)
        marginals=np.stack([np.bincount(bins[:,h],minlength=33) for h in range(2)])
        data[k]=(evidence,pres,X,marginals)
        margins[k]=bins.astype(np.uint8)
    return raw,offsets,data,margins
@lru_cache(maxsize=8000)
def oracle(mask,i,k):
    # Expose one observed field and only its BIO/absence supervision.
    raw,offsets,data,margins=ctx(mask,i)
    if i in POOL:
        cells=jread(ROOT/"cache/acquisition"/(i+".oracle.json"))[k]
    elif i in AD_FIT:
        cells=[r[k] for r in gold(i)["rows"] if k in r]
    else: raise ValueError("forbidden supervision")
    n=int(offsets[-1]);targets=np.zeros(n,dtype=np.int8)
    for v in cells:
        last=-2
        for j in sorted(v["words"]):
            tok=int(offsets[v["page"]])+j
            if 0<=tok<n and not targets[tok]:targets[tok]=2 if j==last+1 else 1
            last=j
    H=margins[k];positive=np.stack([np.bincount(H[targets==h+1,h],minlength=33) for h in range(2)])
    return positive,bool(cells),int((targets!=0).sum())
def update(mask,i,k,par,visible=True):
    _,_,data,_=ctx(mask,i);_,p,_,all_h=data[k]
    pos,has,tokens=oracle(mask,i,k) if visible else (np.zeros_like(all_h),False,0)
    # One exact gradient of balanced binary cross entropy over token B/I logits and field presence.
    prob=expit(CENTERS[None,:]+par[:2,None]);neg=all_h-pos
    denom=np.maximum(1,4*pos.sum(axis=1)+neg.sum(axis=1))
    grad=(4*(pos*(1-prob)).sum(axis=1)-(neg*prob).sum(axis=1))/denom
    presence=float(has)-expit(p+par[2])
    proposal=.995*par+np.r_[4*grad,.35*presence]
    return np.where(visible,proposal,par),tokens,has
def dropped(mask,i,k,par):
    _,_,data,_=ctx(mask,i);e,pres,X,_=data[k]
    if pres+par[2]<0:return tuple(s for s,_,_ in e)
    return tuple(s for s,confidence,n in e if confidence+(par[0] if n==1 else .5*(par[0]+par[1]))<0)
@lru_cache(maxsize=100000)
def loss_cache(mask,i,remove):
    raw=ctx(mask,i)[0];p=raw if not remove else {k:v for k,v in raw.items() if k not in remove}
    return scorer(i).score(p)["loss"]
def loss(mask,i,theta):
    return loss_cache(mask,i,tuple(sorted(s for k in ROW for s in dropped(mask,i,k,theta[k]))))
def zero():return {k:np.zeros(3) for k in ROW}
def x(mask,i,k):return ctx(mask,i)[2][k][2]
def targets(mask,i,k):
    raw=ctx(mask,i)[0];g=gold(i);true=[r[k] for r in g["rows"] if k in r]
    predicted=[v for s,v in raw.items() if not s.startswith("-1:") and s.split(":")[1]==k and v["text"]]
    # Field-wise mistakes and attainable edit savings without exposing any row labels to the policy.
    from scipy.optimize import linear_sum_assignment
    yes={}
    for v in predicted:
        for u in true:
            pair=v["text"],u["text"]
            if pair not in yes:yes[pair]=match(k,pair[0],[u],AD)
    eq=np.array([[int(yes[v["text"],u["text"]]) for u in true] for v in predicted],dtype=float)
    hits=0
    if len(predicted) and len(true):
        a,b=linear_sum_assignment(-eq);hits=int(eq[a,b].sum())
    e=max(len(predicted),len(true))-hits
    return float(e>0),weight(k)*e/max(1,scorer(i).score(raw)["gold_mass"])
@lru_cache(maxsize=20)
def current_models(mask):
    a=[];y=[]
    for i in group_ids(AD_FIT,tuple(map(int,mask))):
        for k in ROW:a.append(x(mask,i,k));y.append(targets(mask,i,k))
    return make_pipeline(StandardScaler(),Ridge(alpha=1.)).fit(a,y)
def rank(mask,ids,seed,which,future=None):
    units=[(i,k) for i in ids for k in ROW];xx=np.stack([x(mask,*u) for u in units])
    model=current_models(mask);cal,immediate=model.predict(xx).T
    if which=="random":s=np.array([stable(seed,"rand",*u) for u in units])
    elif which=="raw":s=1-xx[:,8]
    elif which=="calibrated":s=cal
    elif which=="boundary":s=-abs(np.clip(cal,0,1)-.5)
    elif which=="immediate":s=immediate
    elif which=="future":s=future.predict(xx)
    elif which=="diversity":
        z=StandardScaler().fit_transform(xx);first=int(np.argmax(1-xx[:,12]));remaining=np.ones(len(z),bool);dist=np.full(len(z),np.inf);order=[]
        for _ in units:
            remaining[first]=False;order.append(units[first]);dist=np.minimum(dist,np.square(z-z[first]).sum(axis=1))
            if remaining.any():first=int(np.argmax(np.where(remaining,dist,-1)))
        return order
    else:raise KeyError(which)
    return [units[j] for j in sorted(range(len(units)),key=lambda j:(-s[j],stable(seed,"tie",*units[j])))]
def fit_budget(mask,order,seed,K,trace=False,hidden=False):
    if len(order)<K:raise ValueError("shortfall")
    queried=order[:K];theta=zero();log=[];tokens=0
    # All arms process the identical entire candidate stream. Only supervision masks differ.
    universe=sorted(order,key=lambda q:stable(seed,"update",*q));selected=set(queried)
    schedule=hashlib.sha256();token_count=0
    for step,(i,k) in enumerate(universe):
        n=int(ctx(mask,i)[1][-1]);token_count+=n;schedule.update((iid(i,k)+"\n").encode())
        seen=(i,k) in selected and not hidden
        label,tok,present=update(mask,i,k,theta[k],visible=seen)
        theta[k]=label
        if (i,k) not in selected:continue
        if hidden:present=None
        tokens+=tok
        if trace:log.append(dict(query_id=iid(i,k),attempt_index=queried.index((i,k))+1,update_id=step,has_value=present,supervised_positive_tokens=tok))
    assert len(selected)==K
    return theta,{"accepted":K,"attempts":K,"training_stream_sha":schedule.hexdigest(),"update_opportunities":len(universe),"stream_token_field_pairs":token_count,"labeled_positive_tokens":tokens,"actually_exposed":0 if hidden else K,"label_use":log}
def rotation(args):
    b,q,v=args;mask=str(b);p=ROOT/"results"/f"label_rotation_{b}{q}{v}.json"
    if p.exists():return
    start=clock();future=group_ids(AD_FIT,[v]);acq=group_ids(POOL,[q]);baseline=zero()
    first=[loss(mask,i,baseline) for i in future];units=[(i,k) for i in acq for k in ROW]
    out=[];baselines=[]
    for seed in SEEDS:
        pick=sorted(units,key=lambda u:stable(seed,"single",*u))[:60]
        for i,k in pick:
            th=zero();hidden,_,_=update(mask,i,k,th[k],visible=False)
            assert not np.any(hidden)
            th[k],nt,hs=update(mask,i,k,th[k]);effect=float(np.mean([a-loss(mask,j,th) for j,a in zip(future,first)]))
            out.append(dict(id=i,field=k,seed=seed,x=x(mask,i,k).tolist(),gain=effect,positive_tokens=nt,present=hs))
        for m in METHODS:
            order=rank(mask,acq,seed,m);th,receipt=fit_budget(mask,order,seed,KPOOL)
            scores=[loss(mask,i,th) for i in future]
            baselines.append(dict(method=m,seed=seed,sum_loss=sum(scores),n=len(scores),receipt=receipt))
    save(p,dict(train_fold=b,query_fold=q,future_fold=v,destination_ids=future,rows=out,competitors=baselines,wall_seconds=clock()-start))
def fitted_q(rot):
    groups=[r["query_fold"] for r in rot for v in r["rows"]]
    X=np.array([v["x"] for r in rot for v in r["rows"]]);y=np.array([v["gain"] for r in rot for v in r["rows"]]);g=np.array(groups)
    def fit(X,y,a):return make_pipeline(StandardScaler(),Ridge(alpha=a)).fit(X,y)
    errors={}
    for a in (.1,1.,10.):
        sq=0
        for v in set(groups):
            m=fit(X[g!=v],y[g!=v],a);sq+=np.square(m.predict(X[g==v])-y[g==v]).sum()
        errors[a]=sq
    a=min(errors,key=errors.get)
    candidates={m:sum(v["sum_loss"] for r in rot for v in r["competitors"] if v["method"]==m)/sum(v["n"] for r in rot for v in r["competitors"] if v["method"]==m) for m in METHODS}
    return fit(X,y,a),min(candidates,key=candidates.get),a,candidates
def run():
    rotations=set()
    for held in FOLDS:
        a,b,c=sorted(set(FOLDS)-{held});rotations.update(((a,b,c),(b,c,a),(c,a,b)))
    with ProcessPoolExecutor(max_workers=2) as p:list(p.map(rotation,sorted(rotations)))
    rows=[];use=[];refs={}
    for held in FOLDS:
        train=sorted(set(FOLDS)-{held});mask=mid(train);a,b,c=train
        rot=[jread(ROOT/"results"/f"label_rotation_{i}{j}{k}.json") for i,j,k in ((a,b,c),(b,c,a),(c,a,b))]
        m,compet,alpha,ranking=fitted_q(rot);refs[str(held)]={"comparator":compet,"alpha":alpha,"inner_losses":ranking}
        for seed in SEEDS:
            orders={name:rank(mask,group_ids(POOL,train),seed,name,m) for name in (*METHODS,"future")}
            for name in (*METHODS,"future","masked"):
                order=orders["future" if name=="masked" else name]
                for K in (20,40,KPOOL):
                    th,receipt=fit_budget(mask,order,seed,K,trace=K==KPOOL,hidden=name=="masked")
                    use.append(dict(fold=held,seed=seed,policy=name,K=K,**receipt))
                    for i in group_ids(AD_FIT,[held]):
                        rows.append(dict(id=i,fold=held,seed=seed,policy=name,K=K,loss=loss(mask,i,th)))
    stream(ROOT/"results/label_oof.jsonl.gz",rows);stream(ROOT/"results/label_use.jsonl.gz",use)
    final_rot=[jread(ROOT/"results"/f"label_rotation_{i}{j}{k}.json") for i,j,k in sorted(rotations)]
    m,cb,alpha,_=fitted_q(final_rot);import joblib;joblib.dump(m,ROOT/"models/future_utility.joblib")
    out={name:float(np.mean([r["loss"] for r in rows if r["policy"]==name and r["K"]==KPOOL])) for name in (*METHODS,"future","masked")}
    out["inner_selected"]=float(np.mean([r["loss"] for r in rows if r["K"]==KPOOL and r["policy"]==refs[str(r["fold"])]["comparator"]]))
    save(ROOT/"results/label_summary.json",dict(outer_losses=out,fold_choices=refs,primary_budget=KPOOL,production_comparator=cb,alpha=alpha,seeds=list(SEEDS),rotations=len(rotations),scope="CPU fixed-span BIO/presence adaptation"))
    print(out,flush=True)
if __name__=="__main__":run()
