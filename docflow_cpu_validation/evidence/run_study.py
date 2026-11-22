"""Replay frozen models; ground truth is only read by the scoring stage."""
from common import *
from fields import slots,heuristic,doc_score,match,val
from row_assignment import RowScorer,regroup,signature,MODES,estimate
from name_spans import candidates,train,gate_fit,overlay,guarded,DEFAULT
from collections import Counter
import time,platform,itertools
import numpy as np
COH=read(HERE/"cohorts.json")
def iou(a,b):
    iw=max(0,min(a[2],b[2])-max(a[0],b[0])); ih=max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=iw*ih; den=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area
    return area/den if den>0 else 0.
def name_score(doc,ss,g,p):
    score=doc_score(doc,ss,p,g)
    row={k:score[k] for k in ("loss","weighted_errors","gold_mass")}
    row["fields"]={}
    for k in NAME_KEYS:
        v=p.get("-1:"+k,val()); gs=g["single"].get(k,[]); txt=v["text"].strip()
        positive=int(bool(gs)); returned=int(bool(txt)); ok=int(bool(txt and gs) and match(k,txt,gs,REG))
        loc=[iou([v0/1000 for v0 in v["box"]],x["box"]) for x in gs if v.get("box") and x["page"]==v["page"] and match(k,txt,[x],REG)] if ok else []
        row["fields"][k]={"gold":positive,"pred":returned,"tp":ok,"evidence_iou":max(loc,default=0.),"cross_other":int(bool(txt and not ok) and match(k,txt,g["single"].get(NAME_KEYS[1-NAME_KEYS.index(k)],[]),REG))}
    return row
def source(i,c,fresh):
    if fresh:
        d=document(i); return [(0,heuristic(d,slots(d)))]
    return [(s,frozen_pred(c,i,s)) for s in SEEDS]
def fit_params():
    ids=[i for i,v in REGISTRY.items() if v["role"]=="fit" and v["corpus"]==REG]
    initial,log1=train(ids,[])
    aug,log2=train(ids,COH["registration_tune"])
    gates,log3=gate_fit(ids,aug)
    dump(HERE/"parameters.json",{"row_offsets":estimate(),"rules":DEFAULT,"fit":initial,"adapt":aug,"gate":gates,"fit_scores":log1,"adapt_scores":log2,"gate_scores":log3})
def select(stage,c):
    if stage=="dev":
        return {i:("dev" if m["role"]=="dev" else "supplement") for i,m in REGISTRY.items() if m["corpus"]==c and m["role"] in ("dev","refresh","calibration")}
    old={i:"previous_final" for i,m in REGISTRY.items() if m["corpus"]==c and m["role"]=="final" and (c==AD or "utl" in m["cohorts"])}
    if c==REG:
        for k,ids in COH["registration_holdout"].items():old.update({i:"fresh_"+k for i in ids})
    else: old.update({i:"fresh" for i in COH["fresh"][AD]})
    return old
def validated_name_overlay(doc,base,p):
    assert set(base)==set(p)
    for sid,v in p.items():
        if v==base[sid]:continue
        assert sid in {"-1:"+k for k in NAME_KEYS}
        words=doc["pages"][v["page"]]
        assert v["words"] and v["text"]==" ".join(words[j][0] for j in v["words"]).strip()
        from fields import box_union
        assert v["box"]==box_union([words[j][1] for j in v["words"]])
def run(stage,c):
    params=read(HERE/"parameters.json")
    picked=select(stage,c)
    records=[]; parity=0; legacy=read(WORK/"previous"/"cpu_replay.json")
    cached={}
    for s in SEEDS:
        prefix="dev" if stage=="dev" else "final"
        cached[s]=packed(f"results/evaluations/{prefix}/{c}-{s}-{ARM}-keep_original-11.json")["documents"]
    # Validate the seal once per score job; then only read exact predefined evaluation ids.
    if stage!="dev":
        f=read(HERE/"freeze.json")
        assert all(sha(HERE/n)==h for n,h in f["sha256"].items())
        assert f["fixed_ad_primary"]=="layout_offsets" and f["fixed_registration_primary"]=="guarded_adapt"
    for ix,(i,split) in enumerate(sorted(picked.items())):
        fresh=split.startswith("fresh"); doc=document(i); ss=slots(doc)
        g=fit_gold(i) if stage=="dev" else read(WORK/"store"/"secondary_score_labels"/(i+".json"))
        if c==AD: scorer=RowScorer(g)
        else:
            clock=time.perf_counter(); typ,opts=candidates(doc); elapsed=time.perf_counter()-clock
        for seed,base in source(i,c,fresh):
            entry={"id":i,"split":split,"seed":seed,"scores":{},"ms":{}}
            if c==AD:
                template=REGISTRY.get(i,{}).get("template","unassigned")
                variants={"baseline":base}
                for mode in MODES:
                    t=time.perf_counter(); variants[mode]=regroup(base,template,params["row_offsets"],mode); entry["ms"][mode]=1000*(time.perf_counter()-t)
                sig=signature(base)
                for key,p in variants.items():
                    assert signature(p)==sig
                    entry["scores"][key]=scorer.score(p)
                    entry.setdefault("changed_cells",{})[key]=sum(1 for s,v in p.items() if v["text"].strip() and v!=base[s])
                if ix<2:
                    for key,p in variants.items():
                        ref=doc_score(doc,ss,p,g)
                        assert all(ref[k]==entry["scores"][key][k] for k in ("weighted_errors","gold_mass","perfect_rows","pred_rows","gold_rows")),(key,i)
            else:
                variants={"baseline":base,"rule":overlay(base,typ,opts,params["rules"]),"fit_only":overlay(base,typ,opts,params["fit"]),"adapt_12":overlay(base,typ,opts,params["adapt"]),"guarded_adapt":guarded(base,typ,opts,params["adapt"],params["gate"])}
                entry["template_detected"]=typ
                entry["ms"]["name_candidates"]=elapsed*1000
                for key,p in variants.items():
                    validated_name_overlay(doc,base,p)
                    entry["scores"][key]=name_score(doc,ss,g,p)
                    entry.setdefault("changed_fields",{})[key]=[k for k in NAME_KEYS if p["-1:"+k]!=base["-1:"+k]]
            if i in cached.get(seed,{}):
                ref=cached[seed][i]["score"]; b=entry["scores"]["baseline"]
                assert all(b[k]==ref[k] for k in ("loss","weighted_errors","gold_mass"))
                if c==AD: assert b["perfect_rows"]==ref["perfect_rows"]
                entry["baseline_cache_verified"]=True;parity+=1
            records.append(entry)
        if (ix+1)%100==0: print(c,stage,ix+1,len(picked),flush=True)
    out=HERE/(c+"_"+stage+".jsonl")
    with out.open("w",encoding="utf8") as f:
        for row in records: f.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
    print(stage,c,len(picked),len(records),"baseline cache matches",parity,flush=True)
if __name__=="__main__":
    if sys.argv[1]=="train":fit_params()
    else: run(sys.argv[1],sys.argv[2])
