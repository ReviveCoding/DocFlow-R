from postprocess import *
import statistics as st
import statistics_report as rep

def summarize_original(c):
    s=(17,41,73)
    names=("v0","predicted_net_benefit")
    vals={a:[packed(f"results/evaluations/final/{c}-{k}-{a}-keep_original-11.json") for k in s] for a in names}
    ids=[i for i in vals["v0"][0]["documents"] if "utl" in registry[i]["cohorts"]]
    now=vals["predicted_net_benefit"]
    errors=Counter();weighted=Counter();field=Counter()
    per_field={k:sum(v["score"]["per_key"].get(k,{}).get("gold",0) for i,v in now[0]["documents"].items() if i in ids) for k in ({k for i in ids for k in now[0]["documents"][i]["score"]["per_key"]})}
    for e in now:
        for i in ids:
            sc=e["documents"][i]["score"]
            errors.update(sc["edit_counts"])
            for k,v in sc["per_key"].items():
                n=sum(v.get(t,0) for t in ("extra","omission","substitution"))
                field[k]+=n
                weighted["row" if k in ROW else "scalar"]+=weight(k)*n
    scores={}
    for a in names:
        metrics=vals[a][0]["official_by_cohort"]["utl"]
        scores[a]={k:st.mean(v["official_by_cohort"]["utl"][k] for v in vals[a]) for k in metrics if k.endswith("f1")}
    routed=[packed(f"results/evaluations/final/{c}-{k}-v0-predicted_net_benefit-11.json") for k in s]
    calibration={kind:{m:st.mean(v["calibration_by_cohort"]["utl"][kind][m] for v in routed) for m in ("ece_10","brier","aurc")} for kind in ("raw","calibrated")}
    transitions={k:sum(v["documents"][i]["transitions"][k] for v in routed for i in ids) for k in ("fixed","harmed")}
    roles={}
    for role in ("fit","dev"):
        count=Counter()
        for i in ids_for(c,role):
            g=load_labels(i,role)
            count.update(set(g["single"]))
        roles[role]=dict(count)
    return {"documents":len(ids),"template_groups":len({registry[i]["template"] for i in ids}),"gold_occurrences_one_seed":per_field,"original_v1_edits":dict(errors),"weighted_row_scalar":dict(weighted),"unweighted_field_errors":dict(field),"official_three_seed":scores,"v0_confidence":calibration,"routing_transitions_v0":transitions,"dev_support_by_role":roles}
def order_audit():
    from collections import defaultdict
    ids=ids_for(AD,"dev")
    docs={i:load_document(i) for i in ids}
    ss={i:slots(d) for i,d in docs.items()}
    gold={i:load_labels(i,"dev") for i in ids}
    invariant={i:{**g,"rows":[{k:r[k] for k in ROW if k in r} for r in g["rows"]]} for i,g in gold.items()}
    rep.load_document=lambda i:docs[i]
    rep.slots=lambda doc:ss[doc["id"]]
    _,stats,_=fit_decoder()
    d=defaultdict(list)
    for s in (17,41,73):
        p={i:prediction(AD,s,"predicted_net_benefit",i) for i in ids}
        a={i:regroup(x,registry[i]["template"],stats) for i,x in p.items()}
        for label,outputs in (("baseline",p),("align",a)):
            for m,g in (("original",gold),("same_schema_order",invariant)):
                f1=official(AD,ids,outputs,g)
                d[label+"_"+m].append([f1["line_item_f1"],f1["micro_f1"]])
    return {k:np.mean(v,axis=0).tolist() for k,v in d.items()}
if __name__=="__main__":
    r={c:summarize_original(c) for c in (AD,REG)}
    r["order_audit_line_micro"]=order_audit()
    (outdir/"original_diagnostics.json").write_text(json.dumps(r,allow_nan=False),encoding="utf8")
    print("cached final analysis and developmental scoring diagnostic",r["order_audit_line_micro"],flush=True)
