"""Document support and organization resampling for absent-name/harm outcomes; seed stability."""
from analyze import *
from scipy.stats import beta
from collections import Counter

def exact(k,n):
    if not n:return None
    return [0. if k==0 else float(beta.ppf(.025,k,n-k+1)),1. if k==n else float(beta.ppf(.975,k+1,n-k))]
def names(rows):
    grouping=defaultdict(list)
    for i,grp,base,method in rows:
        absent=base[0]+base[2]==0;was_tp=base[0]>0
        grouping[grp].append(np.array([int(absent),int(absent)*base[1],int(absent)*method[1],int(was_tp),int(was_tp and not method[0])]))
    arr=np.vstack([np.sum(grouping[k],0) for k in sorted(grouping)]);tot=np.sum(arr,0)
    a,old,new,t,harm=map(int,tot);g=len(arr);rng=np.random.default_rng(20261122)
    ds=[];hs=[]
    for _ in range(100):
        ix=rng.integers(0,g,size=(200,g));vals=arr[ix].sum(1)
        ds.extend(np.divide(vals[:,2]-vals[:,1],vals[:,0],out=np.full(200,np.nan),where=vals[:,0]>0));hs.extend(np.divide(vals[:,4],vals[:,3],out=np.full(200,np.nan),where=vals[:,3]>0))
    def result(xx):
        invalid=int(np.isnan(xx).sum());return {"undefined":invalid,"interval98_75":None if invalid else np.quantile(xx,[.00625,.99375]).tolist()}
    return {"documents":len(rows),"organizations":g,"absent_documents":a,"absent_organizations":int(np.count_nonzero(arr[:,0])),"absent_false_predictions":[old,new],
            "absent_fp_cp95_independent_document_assumption":[exact(old,a),exact(new,a)],"absent_paired_delta_cluster":result(ds),"previously_correct":t,
            "previously_correct_orgs":int(np.count_nonzero(arr[:,3])),"previously_correct_harmed":harm,"harmed_cp95_independent_document_assumption":exact(harm,t),"harm_cluster":result(hs)}
def main():
    short=lines("reg_predictions.jsonl");rr={(r["id"],r["arm"]):r for r in short};arc=lines("archived_scores.jsonl.gz")
    prep={"development":names([(i,rr[i,"N00"]["cluster"],rr[i,"N00"]["counts"],rr[i,"N11"]["counts"]) for i in SHORT]),
          "archived":names([(r["id"],r["group"],r["base"],r["method"]) for r in arc if r["arm"]=="N11"])}
    nn=lines("neural_transfer.jsonl.gz");labels=lines("label_oof.jsonl.gz");selected=jread(ROOT/"results/label_summary.json")["fold_choices"]
    by_seed={}
    for s in SEEDS:
        out={}
        for scope in ("dev","refresh"):
            use=[r for r in nn if r["role"]==scope and r["seed"]==s]
            out[scope]=dict(docs=len(use),control=float(np.mean([r["scores"]["C00"]["loss"] for r in use])),method=float(np.mean([r["scores"]["C11"]["loss"] for r in use])))
        for scope,test in (("archived_strict",lambda r:"utl" in r["cohorts"]),("archived_mixed",lambda r:r["old"])):
            use=[r for r in arc if r["arm"]=="C11" and r["seed"]==s and test(r)]
            out[scope]={"docs":len(use),"control":float(np.mean([r['base']['loss'] for r in use])),"method":float(np.mean([r['method']['loss'] for r in use]))}
        ls=[r for r in labels if r["seed"]==s and r["K"]==60]
        out["label"]={"docs":len(set(r["id"] for r in ls)),"control":float(np.mean([r["loss"] for r in ls if r["policy"]==selected[str(r["fold"])]["comparator"]])),
                          "method":float(np.mean([r["loss"] for r in ls if r["policy"]=="future"]))}
        by_seed[str(s)]=out
    query=lines("label_use.jsonl.gz");aq={}
    for mode in ("random","raw","calibrated","boundary","diversity","immediate","future","masked"):
        rows=[r for r in query if r["policy"]==mode and r["K"]==60];labs=[a for r in rows for a in r['label_use']]
        aq[mode]={"runs":len(rows),"attempts":sum(r['attempts'] for r in rows),"has_value":sum(q['has_value'] is True for q in labs),"confirmed_absent":sum(q['has_value'] is False for q in labs),"withheld":sum(q['has_value'] is None for q in labs),"positive_tokens":sum(r['labeled_positive_tokens'] for r in rows)}
    parts={k:jread(ROOT/"results"/(k+".json")).get('wall_seconds') for k in ("input_receipt","cell_summary","rows_summary","reg_summary","neural_summary","service_quality_summary")}
    parts["sum_15_cpu_fit_seconds"]=sum(jread(p)['wall_seconds'] for p in (ROOT/"results").glob("tagger_*.json"))
    parts["sum_12_singleton_rotation_seconds"]=sum(jread(p)['wall_seconds'] for p in (ROOT/"results").glob("label_rotation_*.json"))
    save(ROOT/"results/support_and_seed_audit.json",{"names":prep,"seed":by_seed,"query":aq,"timing_seconds":parts})
if __name__=="__main__":main()
