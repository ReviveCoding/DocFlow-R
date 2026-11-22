from common import *
from summarize import boot
from collections import defaultdict
import numpy as np
def readlines(file):return [json.loads(x) for x in (HERE/file).read_text().splitlines()]
def comparison(d,ids,other=None):
    groups=read(HERE/"cohorts.json")["group"]
    d=np.array(d)
    return {"absolute_difference":float(d.mean()),"docs_ci":boot(d,[groups[i] for i in ids]),"layout_ci":boot(d,other) if other else None,
            "better_tied_worse":[int((d< -1e-10).sum()),int((abs(d)<=1e-10).sum()),int((d>1e-10).sum())]}
def main():
    rows=readlines("ad_incoming_layout.jsonl");co=read(HERE/"cohorts.json");routed={};cpu={}
    for tag in ("dev","supplement","utl","known","mixed","fresh"):
        chosen=[r for r in rows if r["split"]==tag or tag in REGISTRY.get(r["id"],{}).get("cohorts",[])]
        by=defaultdict(list)
        for r in chosen:by[r["id"]].append(r)
        ids=sorted(by);other=None if tag=="fresh" else [REGISTRY[i]["template"] for i in ids]
        loss={k:np.array([np.mean([r["scores"][k]["loss"] for r in by[i]]) for i in ids]) for k in ("baseline","incoming","pooled","oracle_registry")}
        routed[tag]={"documents":len(ids),"routed":sum(by[i][0]["layout"]!="*" for i in ids),"loss":{k:float(v.mean()) for k,v in loss.items()},"vs_original":comparison(loss["incoming"]-loss["baseline"],ids,other),"vs_pooled":comparison(loss["incoming"]-loss["pooled"],ids,other)}
    tables=readlines("cpu_table_runs.jsonl")
    for tag in ("dev","supplement","fresh","fresh_low_overlap","strict"):
        chosen=[r for r in tables if r["split"]==tag or (tag=="fresh_low_overlap" and r["id"] in co["ad_low_overlap"])]
        ids=[r["id"] for r in chosen];other=[REGISTRY[i]["template"] for i in ids] if tag not in ("fresh","fresh_low_overlap") else None
        result={"n":len(ids),"gold_rows":sum(r["scores"]["cpu_aligned"]["gold_rows"] for r in chosen),"methods":{},"effects":{},"p50_s":float(np.median([r["seconds"] for r in chosen])),"p95_s":float(np.quantile([r["seconds"] for r in chosen],.95))}
        losses={}
        for k in ("heuristic","cpu_spans","cpu_aligned"):
            vs=[r["scores"][k] for r in chosen];losses[k]=np.array([v["loss"] for v in vs])
            result["methods"][k]={"loss":float(losses[k].mean()),"pred_rows":sum(v["pred_rows"] for v in vs),"perfect_rows":sum(v["perfect_rows"] for v in vs),
                "weighted_row_errors":int(sum(sum(v["field_row_errors"].values()) for v in vs))}
        for left,right in (("cpu_aligned","heuristic"),("cpu_aligned","cpu_spans")):
            result["effects"][left+" vs "+right]=comparison(losses[left]-losses[right],ids,other)
        if tag=="strict":
            for k in ("neural","neural_scalars_cpu_rows"):
                means=[np.mean([r["scores"][k+str(s)]["loss"] for s in SEEDS]) for r in chosen]; losses[k]=np.asarray(means)
                result["methods"][k]={"loss":float(losses[k].mean()),"perfect_rows_over_three_seeds":sum(r["scores"][k+str(s)]["perfect_rows"] for s in SEEDS for r in chosen)}
            result["effects"]["transfer vs neural"]=comparison(losses["neural_scalars_cpu_rows"]-losses["neural"],ids,other)
        cpu[tag]=result
    dump(HERE/"secondary_summary.json",{"incoming_layout":routed,"cpu_table":cpu})
if __name__=="__main__":main()
