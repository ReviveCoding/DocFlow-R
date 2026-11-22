"""Sealed secondary analysis. Never open historical labels until the new predictions are saved."""
from cells import *
from registration import K,value
from joblib import load
from cpu_table_reader import cell_spans,form_rows
import datetime

def replay():
    os.environ["DF_ARCHIVED_REPLAY"]="1"
    seal=jread(ROOT/"results/policy_freeze.json")
    for f,h in seal["source_sha256"].items():assert shafile(ROOT/f)==h,(f,h)
    cs=seal["arms"]["AD_CELLS"];N=seal["arms"]["REG_NAMES"]
    m=load(ROOT/"models/cell_selector.joblib");fold="1234"
    old_model=dict(np.load(OLD/"evidence/cpu_table_weights.npz"));coh=jread(OLD/"evidence/cohorts.json")
    def records():
        for i in sorted(archived_ids()):
            if i in coh["registration_holdout"]["Short-Form"]:
                vv=value(i,K,N["tag"],"N11",N["gap"])
                yield dict(id=i,corpus=REG,seed=0,group=coh["org"][i],arm="N11",value=vv);continue
            old=i in REGISTRY;d=doc(i);layout,offsets=incoming(fold,i)
            if old:group=REGISTRY[i]["template"]
            else:group="low_overlap" if i in coh["ad_low_overlap"] else "other_fresh"
            bases=[(s,frozen_pred(AD,i,s)) for s in SEEDS] if old else [(0,form_rows(basic(i),cell_spans(d,old_model)))]
            for seed,base in bases:
                cand=proposals(i,base);prob=m.predict_proba([c["f"] for c in cand])[:,1] if cand else []
                cached={}
                for arm in ("C01","C11"):
                    p=dispatch(base,cand,prob,cs["T"],arm);signature0=tuple((s,v["text"],tuple(v.get("words") or [])) for s,v in p.items() if v["text"])
                    if signature0 not in cached:cached[signature0]=regroup(p,layout,offsets,"layout_offsets")
                    yield dict(id=i,corpus=AD,seed=seed,group=group,old=old,arm=arm,pred=cached[signature0])
    pred=ROOT/"cache/archived_predictions.jsonl.gz"
    if not (ROOT/"results/archived_prediction_freeze.json").exists():
        stream(pred,records())
        save(ROOT/"results/archived_prediction_freeze.json",dict(sha256=shafile(pred),policy_sha256=shafile(ROOT/"results/policy_freeze.json"),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope="known exposed historical documents only"))
    assert jread(ROOT/"results/archived_prediction_freeze.json")["sha256"]==shafile(pred)
    baseline={}
    for name in ["ad_incoming_layout","cpu_table_runs","registration-form_score"]:
        for line in (OLD/"evidence"/(name+".jsonl")).open():
            r=json.loads(line);i=r['id']
            if name=="ad_incoming_layout" and r["split"]=="previous_final":baseline[i,r["seed"]]=r["scores"]["incoming"]
            if name=="cpu_table_runs" and r["split"]=="fresh":baseline[i,0]=r["scores"]["cpu_aligned"]
            if name=="registration-form_score" and r["split"]=="fresh_Short-Form":baseline[i,0]=r["scores"]["guarded_adapt"]["fields"][K]
    data=[];last=None
    from registration import confusion
    with gzip.open(pred,"rt",encoding="utf8") as f:
        for line in f:
            r=json.loads(line);i=r["id"];s=r["seed"]
            if last!=i:
                g=jread(OLD/"work/store/secondary_score_labels"/(i+".json"));sc=RowScorer(g);last=i
            base=baseline[i,s];row={k:r[k] for k in ("id","corpus","seed","group","arm")}
            if r["corpus"]==REG:
                tp=base["tp"];row.update(base=[tp,base["pred"]-tp,base["gold"]-tp],method=confusion(K,r["value"],g["single"].get(K,[])))
            else:
                e=sc.score(r["pred"]);row.update(base=base,method=e,cohorts=REGISTRY[i]["cohorts"] if r["old"] else [r["group"]],old=r["old"])
            data.append(row)
    stream(ROOT/"results/archived_scores.jsonl.gz",data)
    save(ROOT/"results/archived_receipt.json",dict(rows=len(data),documents=len({r["id"] for r in data}),all_controls_cached=True,new_confirmatory_documents=0,scorer_sha256=shafile(OLD/"work/src/fields.py"),source_predictions_sha256=shafile(pred)))
if __name__=="__main__":replay()
