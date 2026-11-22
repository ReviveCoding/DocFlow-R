"""Check changed crop/structural evidence, calibrated risk and actual simulated-review targets."""
from service_quality import *
from analyze import lines
from data import norm
from statistics import mean
errtruth=func(ARCHIVE.read("src/policy.py").decode(),"errtruth",globals())

def supported(d,v):
    ids=v.get("words") or [];pg=v.get("page")
    if not isinstance(pg,int) or pg<0 or pg>=len(d["pages"]) or not ids:return False,"no_source"
    words=d["pages"][pg]
    if any(not isinstance(j,int) or j<0 or j>=len(words) for j in ids):return False,"word_index"
    if norm(" ".join(words[j][0] for j in ids))!=norm(v["text"]):return False,"text"
    if list(v.get("box") or [])!=list(box_union([words[j][1] for j in ids])):return False,"box"
    return True,"exact"
def work_audit():
    rows=[];cal={};ranking=[];digests=[]
    logged={(r["id"],r["seed"]):r for r in lines("service_quality.jsonl.gz")}
    for c in (AD,REG):
        model,_=gate(c)
        for seed in SEEDS:
            archives={p:packed(f"results/evaluations/dev/{c}-{seed}-predicted_net_benefit-{p}-11.json") for p in ("predicted_net_benefit","random","raw_confidence","calibrated_error_risk")}
            ref=archives['predicted_net_benefit'];cal[f"{c}/{seed}"]=ref["calibration"]
            for i in sorted(ref["documents"]):
                d=doc(i);g=gold(i);ss=slots(d);by={s["sid"]:s for s in ss};pr=frozen_pred(c,i,seed);mapping=row_mapping(d,ss,g)
                def err(sid):return errtruth(d,by[sid],pr[sid],label_for(by[sid],g,mapping))
                baseline_errors=sum(err(sid)==1 for sid in by)
                for policy,a in archives.items():
                    original=a["documents"][i];query=[e["sid"] for e in original["actions"] if e["action"]=="review"]
                    states=[err(sid) for sid in query]
                    ranking.append(dict(id=i,seed=seed,corpus=c,policy=policy,reviews=len(query),resolved=sum(v is not None for v in states),caught=sum(v==1 for v in states),eligible_errors=baseline_errors))
                reviews={};adopt={};legacy={}
                for e in ref["documents"][i]["actions"]:
                    sid=e["sid"];s=by[sid];o=pr[sid]
                    if e["action"]=="review":
                        reviews[sid]=queried_value(o,label_for(s,g,mapping));continue
                    if "cache_id" not in e:continue
                    txt=cached_raw(e)
                    if not valid_value(s["key"],txt):continue
                    pg,box=roi_for(d,s,o);v=val(txt,list(box),pg,o["words"] if pg==o["page"] else [],o["conf"])
                    legacy[sid]=v
                    if norm(txt)==norm(o["text"]):adopt[sid]=v;continue
                    ids=new_evidence(d,v)
                    if ids is not None and model.predict([crop_features(d,s,o,txt)])[0]>0:adopt[sid]=dict(v,words=ids)
                both=pr|reviews|adopt;before=with_review_protection(d,both,reviews,False);after=with_review_protection(d,both,reviews,True)
                if seed==17:
                    events=ref["documents"][i]["actions"]
                    for key,values in [("legacy",pr|reviews|legacy),("skip",pr|reviews),("gate",both),("current",before),("enhanced",after)]:
                        semantic=[{k:v for k,v in e.items() if k not in ("physical","seconds","cache_id")} for e in events if not (key=="skip" and e["action"]=="crop")]
                        obj={"predictions":values,"actions":semantic}
                        digest=hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
                        digests.append(dict(document_id=i,arm=key,sha256=digest))
                assert all(after.get(sid)==before.get(sid)==both[sid] for sid in reviews)
                assert set(reviews)==set(logged[i,seed]["reviews"])
                obs=[]
                for sid in sorted(set(before)|set(after)):
                    old=before.get(sid,{});new=after.get(sid,{})
                    if norm(old.get("text",""))==norm(new.get("text","")):continue
                    if not new.get("text"):obs.append(dict(sid=sid,kind="removed"));continue
                    ok,reason=supported(d,new)
                    obs.append(dict(sid=sid,kind="emitted",supported=ok,reason=reason,page=new["page"],word_ids=new["words"]))
                rows.append(dict(id=i,seed=seed,corpus=c,changed=obs,review_count=len(reviews)))
    occ={};op={}
    for c in (AD,REG):
        for seed in (*SEEDS,"all"):
            target=[r for r in rows if r["corpus"]==c and (seed=="all" or r["seed"]==seed)]
            events=[e for r in target for e in r["changed"]];em=[e for e in events if e["kind"]=="emitted"]
            occ[f"{c}/{seed}"]={"documents":len(set(r["id"] for r in target)),"document_seed_rows":len(target),"removed":len(events)-len(em),"emitted":len(em),"source_supported":sum(e["supported"] for e in em),"reasons":dict(Counter(e["reason"] for e in em))}
        for policy in archives:
            rr=[r for r in ranking if r["corpus"]==c and r["policy"]==policy];op[c+"/"+policy]={k:sum(r[k] for r in rr) for k in ("reviews","resolved","caught","eligible_errors")}
    names=lines("reg_roles.jsonl");reg={};det=Counter()
    for q in names:
        i=q['id'];source="Short-Form" if i in SHORT else REGISTRY[i]["template"]
        if q["field"]==KREG:det[(source,q["form"])]+=1
        k=source+"/"+q['field'];b=reg.setdefault(k,Counter())
        b.update({"docs":1,"present":int(q["present"]),"available":int(q["candidate_count"]>0),"reachable":int(q["reachable"])})
        if "counts" in q:b.update(dict(zip(("tp","fp","fn"),q['counts'])))
    stream(ROOT/"results/linux_offline_service_hashes.jsonl.gz",digests)
    stream(ROOT/"results/service_provenance.jsonl.gz",rows);stream(ROOT/"results/review_efficiency.jsonl.gz",ranking)
    save(ROOT/"results/operating_audit.json",{"source_witness":occ,"risk":cal,"same_budget_captured":op,"name_by_source_form":reg,"source_vs_detected_form":{k+"/"+v:n for (k,v),n in det.items()}})
if __name__=="__main__":
    KREG=NAME_KEYS[1]
    work_audit()
