from base import *
import gzip
from collections import Counter
from scipy.stats import norm as normal
def lines(name):
    p=ROOT/"results"/name
    with (gzip.open(p,"rt",encoding="utf8") if name.endswith(".gz") else p.open(encoding="utf8")) as f:
        return [json.loads(x) for x in f]
def boot(items,kind="loss"):
    # Each record is document, cluster, [control loss, method loss] or two confusion triples.
    clusters=defaultdict(list);docs=defaultdict(list);of={}
    for i,c,x in items:
        if i in of:assert of[i]==c
        of[i]=c;docs[i].append(x)
    perdoc={}
    for i,vs in docs.items():
        a=np.mean(vs,axis=0);perdoc[i]=a
        clusters[of[i]].append(np.r_[a,1.])
    A=np.stack([np.sum(clusters[k],axis=0) for k in sorted(clusters)])
    def est(x):
        if kind=="loss":return x[...,0]/x[...,-1],x[...,1]/x[...,-1]
        out=[]
        for j in (0,3):
            den=2*x[...,j]+x[...,j+1]+x[...,j+2]
            out.append(np.divide(2*x[...,j],den,out=np.full(den.shape,np.nan),where=den>0))
        return tuple(out)
    v,m=est(A.sum(axis=0));G=len(A);rng=np.random.default_rng(20261122);allq=[]
    for _ in range(100):
        idx=rng.integers(0,G,(200,G));x,y=est(A[idx].sum(axis=1));allq.extend(y-x)
    allq=np.asarray(allq);bad=int((~np.isfinite(allq)).sum())
    ci=None if bad else np.quantile(allq,[.00625,.99375]).tolist()
    out={"documents":len(docs),"clusters":G,"document_seed_rows":len(items),"control":float(v),"method":float(m),"delta":float(m-v),"interval_98_75":ci,"undefined_draws":bad}
    if kind=="loss":
        d=np.array([r[1]-r[0] for r in perdoc.values()])
        out.update(improved=int((d<-1e-12).sum()),tied=int((np.abs(d)<=1e-12).sum()),harmed=int((d>1e-12).sum()),relative_reduction=float(1-m/v) if v else None)
    else:
        arr=np.stack(list(perdoc.values()))
        ca=A.sum(axis=0).astype(int);out["counts"]=[ca[:3].tolist(),ca[3:6].tolist()]
        present=(arr[:,0]+arr[:,2]).astype(bool)
        out.update(present=int(present.sum()),absent=int((~present).sum()),absent_fp=[int(arr[~present,1].sum()),int(arr[~present,4].sum())],recovered=int(((arr[:,0]==0)&(arr[:,3]==1)).sum()),harmed=int(((arr[:,0]==1)&(arr[:,3]==0)).sum()))
    return out,A
def size(A,kind):
    # Simulation for planning only. Independently simulate the centered upper/lower critical quantile,
    # then draw studies under the specified alternative, preserving empirical cluster sizes and dependence.
    if kind=="loss":
        fn=lambda z:(z[...,1]-z[...,0])/z[...,-1];alt,boundary=-.02,-.01
    else:
        fn=lambda z:2*z[...,3]/np.maximum(1,2*z[...,3]+z[...,4]+z[...,5])-2*z[...,0]/np.maximum(1,2*z[...,0]+z[...,1]+z[...,2]);alt,boundary=.04,.02
    theta=float(fn(A.sum(0)));res=[]
    for G in (30,40,60,80,100,150,200,300,400,600,800,1200,1600,2400,3200):
        rnd=np.random.default_rng(77414+G)
        ds=[]
        for _ in range(24):
            ix=rnd.multinomial(G,np.full(len(A),1/len(A)),size=200);ds.extend((fn(ix@A)-theta).tolist())
        d=np.array(ds);critical=np.quantile(d[:2400],.99375 if kind=="loss" else .00625)
        samples=alt+d[2400:]+critical
        power=float(np.mean(samples<boundary if kind=="loss" else samples>boundary))
        res.append([G,power])
    return {"pilot_clusters":len(A),"replicates_for_critical_value":2400,"simulated_studies_per_grid":2400,"effect_assumption":alt,"practical_boundary":boundary,
            "first_grid_at_80pct":next((n for n,p in res if p>=.80),None),"grid":res,"scope":"scenario planning, not independent power evidence; especially sparse in registration"}
def run():
    out={};power={};cell=lines("cell_oof.jsonl");row=lines("rows_oof.jsonl");reg=lines("reg_predictions.jsonl")
    ad=lambda i:ROWINFO[i]["component"]
    out["cell_oof"]={}
    for arm in ("C11","C01","C10","amount","desc"):
        out["cell_oof"][arm],A=boot([(r["id"],ad(r["id"]),[r["scores"]["C00"]["loss"],r["scores"][arm]["loss"]]) for r in cell])
        if arm=="C11":power['AD_CELLS_cpu']=size(A,"loss")
        out["cell_oof"][arm].update(gold_rows=sum(r["scores"]["C00"]["gold_rows"] for r in cell),perfect_before=sum(r["scores"]["C00"]["perfect_rows"] for r in cell),
            perfect_after=sum(r["scores"][arm]["perfect_rows"] for r in cell),pred_rows_before=sum(r["scores"]["C00"]["pred_rows"] for r in cell),pred_rows_after=sum(r["scores"][arm]["pred_rows"] for r in cell))
    out["candidate_reach"]={k:{v:np.sum([r[v][k] for r in cell],axis=0).astype(int).tolist() for v in ("original_reach","reach")} for k in ("sub_amount","program_desc")}
    out["row_oof"],_=boot([(r["id"],ad(r["id"]),[r["base"],r["alt"]]) for r in row])
    out["row_oof"].update(active_documents=sum(r["updated_blocks"]>0 for r in row),eligible_blocks=sum(r["eligible_blocks"] for r in row),active_blocks=sum(r["updated_blocks"] for r in row),gold_rows=sum(r["gold_rows"] for r in row),perfect_before=sum(r["control_rows"] for r in row),perfect_after=sum(r["alt_rows"] for r in row))
    idx={(r["id"],r["arm"]):r for r in reg}
    out["names_oof"]={}
    for arm in ("N11","N10","N01","N_line"):
        out["names_oof"][arm],A=boot([(i,ad(i),idx[i,"N00"]["counts"]+idx[i,arm]["counts"]) for i in SHORT],"f1")
        if arm=="N11":power["REG_NAMES_twelve_orgs"]=size(A,"f1")
    lab=lines("label_oof.jsonl.gz");se=jread(ROOT/"results/label_summary.json");idx={(r["id"],r["seed"],r["K"],r["policy"]):r["loss"] for r in lab}
    out["label_oof"]={}
    for K in (20,40,60):
        out["label_oof"][str(K)]={}
        for alt in ("random","raw","calibrated","boundary","diversity","immediate","future","masked"):
            data=[]
            for i in AD_FIT:
                ctl=se["fold_choices"][str(fold(i))]["comparator"]
                for s in SEEDS:data.append((i,ad(i),[idx[i,s,K,ctl],idx[i,s,K,alt]]))
            out["label_oof"][str(K)][alt]=boot(data)[0]
    out["label_masked_vs_future"]=boot([(i,ad(i),[idx[i,s,60,"masked"],idx[i,s,60,"future"]]) for i in AD_FIT for s in SEEDS])[0]
    utilities=[v["gain"] for p in (ROOT/"results").glob("label_rotation_*.json") for v in jread(p)["rows"]]
    out["singleton_utilities"]={"comparisons":len(utilities),"positive":sum(x>1e-12 for x in utilities),"zero":sum(abs(x)<=1e-12 for x in utilities),"negative":sum(x < -1e-12 for x in utilities),"range":[min(utilities),max(utilities)]}
    rls=[r for h in FOLDS for r in lines(f"relation_data_{h}.jsonl.gz")];pr={(r["id"],r["seed"]):r["loss"] for r in rls if r["arm"]=="field"}
    out["relation_cost"]={};costs=[r for h in FOLDS for r in lines(f"relation_queries_{h}.jsonl.gz")]
    for a in ("pair","whole_row"):
        out["relation_cost"][a]={}
        for price in (.5,1.,2.,4.):
            vs=[r for r in rls if r["arm"]==a and r["price"]==price];q=[r for r in costs if r["arm"]==a and r["price"]==price]
            stat=boot([(r["id"],ad(r["id"]),[pr[r["id"],r["seed"]],r["loss"]]) for r in vs])[0]
            stat.update(attempts=sum(r["attempts"] for r in q),resolved=sum(r["resolved"] for r in q),supervised_pairs=sum(r["valid_pair_supervision"] for r in q));out["relation_cost"][a][str(price)]=stat
    nn=lines("neural_transfer.jsonl.gz");out["neural"]={}
    for role in ("dev","refresh","both"):
        vs=[r for r in nn if role=="both" or r["role"]==role];out["neural"][role]={}
        for arm in ("C11","C01","C10","amount","desc"):
            stat,A=boot([(r["id"],r["group"],[r["scores"]["C00"]["loss"],r["scores"][arm]["loss"]]) for r in vs])
            out["neural"][role][arm]=stat
            if role=="both" and arm=="C11":power["AD_CELLS_neural_replay"]=size(A,"loss")
        out["neural"][role]["rows"]=boot([(r["id"],r["group"],[r["rows"]["R_best"]["loss"],r["rows"]["R_shrink"]["loss"]]) for r in vs])[0]
    arc=lines("archived_scores.jsonl.gz");out["archived"]={}
    for group,crit in [("mixed",lambda r:r["old"]),("strict",lambda r:"utl" in r["cohorts"]),("known",lambda r:"known" in r["cohorts"]),("cpu141",lambda r:not r["old"]),("cpu19",lambda r:r["group"]=="low_overlap")]:
        vs=[r for r in arc if r["arm"]=="C11" and crit(r)]
        if not vs:continue
        stat,_=boot([(r["id"],r["group"] if r["old"] else r["id"],[r["base"]["loss"],r["method"]["loss"]]) for r in vs])
        stat.update(perfect_before=sum(r["base"]["perfect_rows"] for r in vs),perfect_after=sum(r["method"]["perfect_rows"] for r in vs),gold_rows_with_seeds=sum(r["base"]["gold_rows"] for r in vs))
        out["archived"][group]=stat
    out["archived"]["names"]=boot([(r["id"],r["group"],r["base"]+r["method"]) for r in arc if r["arm"]=="N11"],"f1")[0]
    service=lines("service_quality.jsonl.gz");out['service_quality']={}
    for c in (AD,REG):
        rr=[r for r in service if r["corpus"]==c]
        out['service_quality'][c]={}
        for a,b in (("legacy","skip"),("legacy","gate"),("skip","gate"),("current","enhanced")):
            out['service_quality'][c][a+"/"+b]=boot([(r["id"],r["group"],[r["scores"][a],r["scores"][b]]) for r in rr])[0]
        ev=[e for r in rr for e in r["changed_events"]]
        out['service_quality'][c]["events"]={"review":sum(len(r["reviews"]) for r in rr),"crop_attempts":sum(r["crops"] for r in rr),"changed":len(ev),"accepted":sum(e["accepted"] for e in ev),"source_supported":sum(e["source_supported"] for e in ev)}
    save(ROOT/"results/statistics.json",out);save(ROOT/"results/power_scenarios.json",power)
if __name__=="__main__":run()
