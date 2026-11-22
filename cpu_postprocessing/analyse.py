import time
from postprocess import *
import statistics_report as report
from vrdu.benchmark_utils import get_matching_result_per_doc
from vrdu.match_utils import DefaultMatch

seeds=(17,41,73)
arm="predicted_net_benefit"
def atomic(name,payload):
    dst=outdir/name
    t=dst.with_suffix(".part")
    t.write_text(json.dumps(payload,allow_nan=False),encoding="utf8")
    t.replace(dst)

def main():
    start=time.perf_counter()
    entity1=("AAA",(0,0,0,0,0),[])
    entity2=("BBB",(0,0,0,0,0),[])
    gt=[(("channel","program_desc"),[(entity1,entity2)])]
    exact=[(("channel","program_desc"),(entity1,entity2))]
    reversed_pair=[(("program_desc","channel"),(entity2,entity1))]
    unit=[len(get_matching_result_per_doc(gt,p,{"channel":DefaultMatch,"program_desc":DefaultMatch})[0]) for p in (exact,reversed_pair)]
    model,stats,train=fit_decoder()
    print("decoder",train,"order test",unit,flush=True)
    audit={"training":train,"row_permutation_control":unit,"script_sha256":{f:hashlib.sha256((outdir/f).read_bytes()).hexdigest() for f in ("postprocess.py","analyse.py")},"arm":arm}
    for c,role_names,stage in [(REG,("dev",),"dev"),(AD,("dev",),"dev"),(REG,("refresh","calibration"),"supplement"),(AD,("refresh","calibration"),"supplement")]:
        ids=sorted(i for role in role_names for i in ids_for(c,role))
        docs={i:load_document(i) for i in ids}
        all_slots={i:slots(d) for i,d in docs.items()}
        gold={i:load_labels(i,registry[i]["role"]) for i in ids}
        # Cache immutable inputs for repeated calls to the original scorer.
        report.load_document=lambda i:docs[i]
        report.slots=lambda d:all_slots[d["id"]]
        ref_gold={i:{**g,"rows":[{k:r[k] for k in ROW if k in r} for r in g["rows"]]} for i,g in gold.items()}
        gold_order=sum(list(row)==[k for k in ROW if k in row] for g in gold.values() for row in g["rows"])
        nr=sum(len(g["rows"]) for g in gold.values())
        ready=defaultdict(dict)
        for i in ids:
            outs=[prediction(c,s,arm,i) for s in seeds]
            for s,p in zip(seeds,outs):ready[f"single{s}"][i]=p
            voted=consensus(outs)
            ready["vote"][i]=voted
            if c==AD:
                for s,p in zip(seeds,outs):
                    ready[f"prune{s}"][i]=prune(p,docs[i],model)
                    ready[f"align{s}"][i]=regroup(p,registry[i]["template"],stats)
                ready["vote+prune"][i]=prune(voted,docs[i],model)
        results={}
        for name,outputs in ready.items():
            original=official(c,ids,outputs,gold) if stage=="dev" else {}
            summary={k:original[k] for k in ("micro_f1","macro_f1","line_item_f1","file_date_f1","signer_name_f1") if k in original}
            if stage=="dev" and c==AD and (name.startswith("single") or name=="vote"):
                normalized=official(c,ids,outputs,ref_gold)
                summary.update(order_insensitive_line_f1=normalized["line_item_f1"],order_insensitive_micro=normalized["micro_f1"])
            scores={i:doc_score(docs[i],all_slots[i],outputs[i],gold[i]) for i in ids}
            losses=np.array([scores[i]["loss"] for i in ids])
            if stage=="dev" and name.startswith("single"):
                s=int(name[6:])
                old=packed(f"results/evaluations/dev/{c}-{s}-{arm}-keep_original-11.json")
                assert max(abs(v-old["documents"][i]["score"]["loss"]) for i,v in zip(ids,losses))<1e-12
                assert max(abs(x-old["official"][k]) for k,x in original.items())<1e-12
            summary.update(mean_loss=float(losses.mean()),losses=losses.tolist(),perfect_rows=sum(v["perfect_rows"] for v in scores.values()),row_den=sum(v["row_den"] for v in scores.values()),pred_rows=sum(v["pred_rows"] for v in scores.values()))
            results[name]=summary
        fold_groups=[registry[i]["duplicate_group"] for i in ids]; groups=sorted(set(fold_groups))
        rng=np.random.default_rng(20261121)
        samples=rng.integers(0,len(groups),size=(20000,len(groups)))
        mass=np.array([fold_groups.count(g) for g in groups])
        def effect(values):
            grouped=np.array([sum(d for d,fg in zip(values,fold_groups) if fg==g) for g in groups])
            lo,hi=np.quantile(grouped[samples].sum(axis=1)/mass[samples].sum(axis=1),[.025,.975])
            return {"delta":float(np.mean(values)),"paired95":[lo,hi],"better_equal_worse":[int(sum(values<-1e-10)),int(sum(abs(values)<=1e-10)),int(sum(values>1e-10))]}
        base_l=np.mean([results[f"single{s}"]["losses"] for s in seeds],axis=0)
        families={"baseline":[f"single{s}" for s in seeds],"vote":["vote"]}
        if c==AD:families.update(prune=[f"prune{s}" for s in seeds],align=[f"align{s}" for s in seeds],vote_prune=["vote+prune"])
        summary={}
        for name,rr in families.items():
            vals=np.mean([results[k]["losses"] for k in rr],axis=0)
            sm=effect(vals-base_l)
            sm.update({metric:float(np.mean([results[k][metric] for k in rr])) for metric in results[rr[0]] if metric!="losses"})
            summary[name]=sm
        train_templates={registry[i]["template"] for i in ids_for(c,"fit")}
        novel=[j for j,i in enumerate(ids) if registry[i]["template"] not in train_templates]
        record={"n":len(ids),"clusters":len(groups),"gold_rows":nr,"gold_same_key_order":gold_order,"ids":ids,"sets":list(role_names),"summary":summary,"novel_template_docs":len(novel),"individuals":results}
        if novel:record["novel_loss"]={name:float(np.mean([np.mean([results[v]["losses"][j] for v in vv]) for j in novel])) for name,vv in families.items()}
        audit[f"{c}/{stage}"]=record
        atomic("cpu_replay.json",audit)
        print(c,stage,len(ids),nr,gold_order,[(name,round(v["mean_loss"],5),round(v.get("micro_f1",0),5)) for name,v in summary.items()],round(time.perf_counter()-start,1),flush=True)
    print("verified all developmental replays",flush=True)
if __name__=="__main__":
    main()
