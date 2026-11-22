from postprocess import *
from difflib import SequenceMatcher
import re
from fields import valid_value, roi_for, row_mapping, label_for, queried_value
from policy import feature
from time import perf_counter

seeds=(17,41,73)
arm="predicted_net_benefit"
def read_crop(crop):
    name=crop["cache_id"];tag=crop["reader_tag"]
    saved=packed(f"store/reruns/{tag}/{name[:2]}/{name}.json")
    assert saved["state"]==crop["state"]
    return saved["raw"]
def features(doc,slot,source,candidate):
    old=norm(source["text"])
    new=norm(candidate)
    token_old=set(old.split())
    token_new=set(new.split())
    return feature(doc,slot,source)+[
        len(candidate.splitlines()),len(new),len(token_new),len(new)/(len(old)+1),
        SequenceMatcher(None,old,new,autojunk=False).ratio(),
        len(token_old & token_new)/max(1,len(token_old|token_new)),
        int(bool(old and old in new)),int(bool(new and new in old)),
        sum(ch.isdigit() for ch in new)/max(1,len(new)),sum(ch.isalpha() for ch in new)/max(1,len(new)),
        int(bool(re.fullmatch(r"[\d\s.,$/:%()+-]+",new))),int(len(candidate.split())==1),
    ]
def train_gate(c):
    X,y,w=[],[],[]
    train_docs=set()
    for i in ids_for(c,"fit"):
        doc=load_document(i);sl={s["sid"]:s for s in slots(doc)}
        arms=[a for a in ("oof0","oof1","oof2") if f"results/panels/{c}-17-{a}/{i}.json" in archive.NameToInfo]
        assert len(arms)==1
        which=arms[0]
        rows=packed(f"results/panels/{c}-17-{which}/{i}.json")
        pred=prediction(c,17,which,i)
        for row in rows:
            sid=row["sid"];orig=pred[sid];rec=row["crop"]
            if "cache_id" not in rec:continue
            text=read_crop(rec)
            if rec["state"]!="ok" or not valid_value(sl[sid]["key"],text) or norm(orig["text"])==norm(text):continue
            X.append(features(doc,sl[sid],orig,text))
            y.append(row["gains"]["crop"]);w.append(row["w"])
            train_docs.add(i)
    model=RandomForestRegressor(n_estimators=120,max_depth=8,min_samples_leaf=8,max_features=.8,random_state=17,n_jobs=1)
    model.fit(X,y,sample_weight=w)
    return model,{"seen":len(train_docs),"examples":len(y),"improved":sum(v>0 for v in y),"harmed":sum(v<0 for v in y),"neutral":sum(v==0 for v in y)}

def run(c):
    gate,fit=train_gate(c)
    ids=ids_for(c,"dev")
    modes=("original","both","review_only_fixed","guard_both","crop_only_fixed","guard_crop_only")
    losses={name:np.zeros((len(ids),len(seeds))) for name in modes}
    counts=Counter()
    for sidx,seed in enumerate(seeds):
        old=packed(f"results/evaluations/dev/{c}-{seed}-{arm}-predicted_net_benefit-11.json")
        for j,i in enumerate(ids):
            d=load_document(i);g=load_labels(i,"dev");ss=slots(d);lookup={s["sid"]:s for s in ss}
            original=prediction(c,seed,arm,i)
            review={};extra={};gated={}
            for event in old["documents"][i]["actions"]:
                sid=event["sid"];v=original[sid];slot=lookup[sid]
                if event["action"]=="review":
                    lab=label_for(slot,g,row_mapping(d,ss,g))
                    review[sid]=queried_value(v,lab)
                    counts["review"]+=1
                    continue
                if "cache_id" not in event: continue
                counts["crop"]+=1
                raw=read_crop(event);roi=roi_for(d,slot,v)
                if not valid_value(slot["key"],raw):continue
                p,box=roi
                vv=val(raw,list(box),p,v["words"] if p==v["page"] else [],v["conf"])
                extra[sid]=vv
                if norm(v["text"])==norm(raw):continue
                counts["text_changes"]+=1
                if gate.predict([features(d,slot,v,raw)])[0]>0:
                    gated[sid]=vv
                    counts["accepted_changed"]+=1
            scores={}
            def score(edits):
                sig=tuple(sorted((k,v["text"]) for k,v in edits.items()))
                if sig not in scores:scores[sig]=doc_score(d,ss,original|edits,g)["loss"]
                return scores[sig]
            for name,ed in zip(modes,({},review|extra,review,review|gated,extra,gated)):
                losses[name][j,sidx]=score(ed)
            assert abs(losses["both"][j,sidx]-old["documents"][i]["score"]["loss"])<1e-12
    clusters=list(dict.fromkeys(registry[i]["duplicate_group"] for i in ids))
    assert len(ids)==len(clusters)
    draws=np.random.default_rng(20261121).integers(0,len(ids),size=(20000,len(ids)))
    out={}
    for name,mat in losses.items():
        bydoc=mat.mean(axis=1)
        comparisons={}
        for base in ("original","both","review_only_fixed"):
            dlt=bydoc-losses[base].mean(axis=1)
            ci=np.quantile(dlt[draws].mean(axis=1),[.025,.975])
            comparisons[base]=[float(dlt.mean()),ci.tolist()]
        out[name]={"loss":float(bydoc.mean()),"paired":comparisons}
    return {"documents":len(ids),"fit":fit,"counts":dict(counts),"effect":out}
if __name__=="__main__":
    results={}
    for c in (REG,AD):
        z=run(c);results[c]=z
        print(c,z["fit"],z["counts"], {k:round(v["loss"],5) for k,v in z["effect"].items()} ,flush=True)
    (outdir/"crop_replay.json").write_text(json.dumps(results,allow_nan=False),encoding="utf8")
