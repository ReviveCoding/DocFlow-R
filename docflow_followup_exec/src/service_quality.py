from base import *
import re,ast,math,zipfile
from difflib import SequenceMatcher
from sklearn.ensemble import RandomForestRegressor
from data import norm
from fields import valid_value,roi_for,row_mapping,label_for,queried_value,doc_score,schema
from collections import Counter
sys.path.insert(0,str(ROOT/"deployment"))
from serving_policy import with_review_protection

def func(source,key,scope):
    tree=ast.parse(source);fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==key)
    exec(ast.get_source_segment(source,fn),scope);return scope[key]
feature=func(ARCHIVE.read("src/policy.py").decode(),"feature",globals())
with zipfile.ZipFile(ROOT.parent/"docflow_result_review/source/DocFlow_R_CPU_Postprocessing_Evidence_20261122.zip") as z:
    crop_features=func(z.read("crop_acceptance.py").decode(),"features",globals())
def cached_raw(event):
    name=event["cache_id"];src=packed(f"store/reruns/{event['reader_tag']}/{name[:2]}/{name}.json")
    assert src["state"]==event["state"]
    return src["raw"]
def gate(c):
    X=[];y=[];w=[];seen=set()
    for i in sorted(j for j,m in REGISTRY.items() if m["corpus"]==c and m["role"]=="fit"):
        which=next(a for a in ("oof0","oof1","oof2") if f"results/panels/{c}-17-{a}/{i}.json" in ARCHIVE.NameToInfo)
        panel=packed(f"results/panels/{c}-17-{which}/{i}.json");pr=packed(f"results/predictions/{c}-17-{which}/{i}.json")
        d=doc(i);ss={s["sid"]:s for s in slots(d)}
        for r in panel:
            e=r["crop"];sid=r["sid"];v=pr[sid]
            if "cache_id" not in e or e["state"]!="ok":continue
            txt=cached_raw(e)
            if norm(txt)==norm(v["text"]) or not valid_value(ss[sid]["key"],txt):continue
            X.append(crop_features(d,ss[sid],v,txt));y.append(r["gains"]["crop"]);w.append(r["w"]);seen.add(i)
    model=RandomForestRegressor(n_estimators=120,max_depth=8,min_samples_leaf=8,max_features=.8,random_state=17,n_jobs=1)
    model.fit(X,y,sample_weight=w);return model,{"examples":len(y),"documents":len(seen),"positive_gain":sum(v>0 for v in y)}
def new_evidence(d,v):
    box=v["box"];w=d["pages"][v["page"]]
    ii=[j for j,word in enumerate(w) if box[0]<=center(word[1])[0]<=box[2] and box[1]<=center(word[1])[1]<=box[3]]
    want=norm(v["text"]).split();text=[norm(w[j][0]) for j in ii]
    pos=next((a for a in range(len(text)-len(want)+1) if want and text[a:a+len(want)]==want),None)
    return None if pos is None else ii[pos:pos+len(want)]
def work():
    records=[];training={};tot=Counter();start=clock()
    for c in (AD,REG):
        model,training[c]=gate(c);ids=[i for i,m in REGISTRY.items() if m["corpus"]==c and m["role"]=="dev"]
        for seed in SEEDS:
            ref=packed(f"results/evaluations/dev/{c}-{seed}-predicted_net_benefit-predicted_net_benefit-11.json")["documents"]
            for i in ids:
                d=doc(i);pr=frozen_pred(c,i,seed);ss=slots(d);by={s["sid"]:s for s in ss};g=gold(i);rr={};gg={};legacy={};events=[]
                for e in ref[i]["actions"]:
                    sid=e["sid"];s=by[sid];orig=pr[sid]
                    if e["action"]=="review":
                        v=queried_value(orig,label_for(s,g,row_mapping(d,ss,g)));rr[sid]=v;continue
                    if "cache_id" not in e:continue
                    txt=cached_raw(e)
                    if not valid_value(s["key"],txt):continue
                    page,box=roi_for(d,s,orig);v=val(txt,list(box),page,orig["words"] if page==orig["page"] else [],orig["conf"])
                    legacy[sid]=v
                    if norm(v["text"])==norm(orig["text"]):
                        gg[sid]=v;continue
                    words=new_evidence(d,v);gain=float(model.predict([crop_features(d,s,orig,txt)])[0])
                    adopted=words is not None and gain>0
                    if adopted:gg[sid]=dict(v,words=words)
                    events.append(dict(sid=sid,source_supported=words is not None,positive_gain=gain>0,accepted=adopted))
                skip=pr|rr;both=skip|legacy;candidate=skip|gg
                configs={"original":pr,"legacy":both,"skip":skip,"gate":candidate,
                         "current":with_review_protection(d,candidate,rr,False),"enhanced":with_review_protection(d,candidate,rr,True)}
                results={}
                for mode,p in configs.items():
                    res=scorer(i).score(p) if c==AD else doc_score(d,ss,p,g)
                    results[mode]=res["loss"]
                assert abs(results["legacy"]-ref[i]["score"]["loss"])<1e-12
                records.append(dict(id=i,corpus=c,seed=seed,group=REGISTRY[i]["template"] if c==AD else jread(OLD/"evidence/cohorts.json")["org"][i],scores=results,reviews=list(rr),crops=len([v for v in ref[i]["actions"] if v["action"]=="crop"]),changed_events=events))
    stream(ROOT/"results/service_quality.jsonl.gz",records)
    save(ROOT/"results/service_quality_summary.json",dict(training=training,documents=len({r["id"] for r in records}),records=len(records),legacy_cache_matches=len(records),wall_seconds=clock()-start))
if __name__=="__main__":work()
