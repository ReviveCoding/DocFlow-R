"""Paired document estimates. One average per document even with three cached seeds."""
from common import *
from collections import defaultdict,Counter
import numpy as np
coh=read(HERE/"cohorts.json")
def boot(delta,groups):
    labs=list(dict.fromkeys(groups))
    delta=np.asarray(delta,float)
    if len(labs)<2:return {"groups":len(labs),"ci95":None,"ci9875":None}
    loc={v:n for n,v in enumerate(labs)}
    x=np.array([loc[v] for v in groups])
    sums=np.bincount(x,weights=delta,minlength=len(labs)); nums=np.bincount(x,minlength=len(labs))
    rng=np.random.default_rng(20261122)
    samples=[]
    for _ in range(40):
        draw=rng.integers(0,len(labs),(500,len(labs)))
        samples.extend(sums[draw].sum(axis=1)/nums[draw].sum(axis=1))
    q=np.quantile(samples,[.00625,.025,.975,.99375])
    return {"groups":len(labs),"ci95":q[[1,2]].tolist(),"ci9875":q[[0,3]].tolist()}
def modeset(c):
    return (("layout_offsets","baseline"),("one_to_one_height","baseline"),("layout_offsets","one_to_one_height"),("layout_offsets","pooled_offsets"),("pooled_offsets","one_to_one_height")) if c==AD else (("guarded_adapt","baseline"),("guarded_adapt","rule"),("guarded_adapt","fit_only"),("guarded_adapt","adapt_12"))
def summarise(c,rows):
    if not rows:return {}
    by=defaultdict(list)
    for r in rows:by[r['id']].append(r)
    ids=sorted(by); seeds=sorted(set(r["seed"] for r in rows))
    assert all(sorted(x["seed"] for x in by[i])==seeds for i in ids)
    keys=list(rows[0]["scores"])
    def g(i):return coh["group"][i]
    def h(i):return REGISTRY[i]["template"] if c==AD and i in REGISTRY else coh["org"][i] if c==REG else None
    output={"documents":len(ids),"runs":len(rows),"cache_matches":sum(r.get("baseline_cache_verified",False) for r in rows),"seeds":seeds,"methods":{},"comparisons":{}}
    if c==REG:output["detected_templates"]=dict(Counter(by[i][0]["template_detected"] for i in ids))
    losses={}; losses_seed={}
    for k in keys:
        loss=np.array([[v["scores"][k]["loss"] for v in sorted(by[i], key=lambda x:x['seed'])] for i in ids]); losses[k]=loss.mean(axis=1); losses_seed[k]=loss
        result={"mean_loss":float(loss.mean()),"seed_losses":list(loss.mean(axis=0))}; output["methods"][k]=result
        entries=[r["scores"][k] for r in rows]
        if c==AD:
            result["perfect_rows"]=sum(r["perfect_rows"] for r in entries)
            # Both sides of the row accuracy ratio count every evaluated seed.
            result["gold_rows"]=sum(r["gold_rows"] for r in entries)
            result["unique_gold_rows"]=sum(by[i][0]["scores"][k]["gold_rows"] for i in ids)
            result["row_errors"]={j:sum(v["field_row_errors"][j] for v in entries) for j in ROW}
            result["changes"]=sum(r["changed_cells"][k] for r in rows)
        else:
            result["fields"]={}
            for field in NAME_KEYS:
                per=[]
                for seed in seeds:
                    selected=[r["scores"][k]["fields"][field] for r in rows if r["seed"]==seed]
                    truth=sum(v["gold"] for v in selected); pred=sum(v["pred"] for v in selected); tp=sum(v["tp"] for v in selected)
                    per.append({"gold":truth,"pred":pred,"tp":tp,"f1":2*tp/(truth+pred) if truth+pred else 0,"precision":tp/pred if pred else 0,"recall":tp/truth if truth else 0,"evidence_iou_given_tp":sum(v["evidence_iou"] for v in selected)/tp if tp else 0,
                                "cross_other":sum(v["cross_other"] for v in selected),"missing_positive":sum(v["gold"] and not v["pred"] for v in selected),"wrong_text_positive":sum(v["gold"] and v["pred"] and not v["tp"] for v in selected),"extra_when_absent":sum(v["pred"] and not v["gold"] for v in selected)})
                result["fields"][field]={"gold":truth,"per_seed":per,**{metric:float(np.mean([s[metric] for s in per])) for metric in ("tp","pred","f1","precision","recall","evidence_iou_given_tp","cross_other","missing_positive","wrong_text_positive","extra_when_absent")}}
    for k,b in modeset(c):
        d=losses[k]-losses[b]; meanb=float(losses[b].mean())
        info={"effect":float(d.mean()),"relative_reduction":float(-d.mean()/meanb) if meanb else None,
              "better_tied_worse":[int((d< -1e-10).sum()),int((abs(d)<=1e-10).sum()),int((d>1e-10).sum())],
              "doc_boot":boot(d,[g(i) for i in ids]),"seed_effects":list((losses_seed[k]-losses_seed[b]).mean(axis=0))}
        if h(ids[0]) is not None:info["template_or_org_boot"]=boot(d,[h(i) for i in ids])
        high=np.argsort(-d); low=np.argsort(d)
        info["worst"]=[{"id":ids[j],"delta":float(d[j])} for j in high[:3] if d[j]>1e-10]
        info["best"]=[{"id":ids[j],"delta":float(d[j])} for j in low[:3] if d[j]< -1e-10]
        output["comparisons"][k+" vs "+b]=info
    if c==AD:
        ms=np.asarray([r['ms']['layout_offsets'] for r in rows]);output['ms']={"median":float(np.median(ms)),"p95":float(np.quantile(ms,.95))}
    else:
        ms=np.asarray([by[i][0]['ms']['name_candidates'] for i in ids]);output['ms']={"median":float(np.median(ms)),"p95":float(np.quantile(ms,.95))}
    return output
def main():
    res={}
    for c in (AD,REG):
        rr=[json.loads(s) for stage in ("dev","score") for s in (HERE/(c+"_"+stage+".jsonl")).read_text().splitlines()]
        seen_train={v["template"] for v in REGISTRY.values() if v["role"]=="fit" and v["corpus"]==c}
        cohorts={split:[r for r in rr if r["split"]==split] for split in sorted({r["split"] for r in rr})}
        if c==AD:
            for label in ("utl","known","mixed"):cohorts["original_"+label]=[r for r in cohorts["previous_final"] if label in REGISTRY[r["id"]]["cohorts"]]
            for label in ("dev","supplement"):
                for tag in ("seen","unseen"):
                    cohorts[label+"_"+tag]=[r for r in cohorts[label] if (REGISTRY[r["id"]]["template"] in seen_train)==(tag=="seen")]
            cohorts["fresh_low_overlap"]=[r for r in cohorts["fresh"] if r["id"] in coh["ad_low_overlap"]]
        else:
            original_orgs={coh["org"][i] for i in REGISTRY if REGISTRY[i]["corpus"]==REG}
            cohorts["fresh_short_new_org"]=[r for r in cohorts["fresh_Short-Form"] if coh["org"][r["id"]] not in original_orgs]
        res[c]={k:summarise(c,v) for k,v in cohorts.items()}
    dump(HERE/"summary.json",res)
if __name__=="__main__": main()
