"""Recover frozen sources, build OCR-only duplicate groups and isolate secondary evaluation labels."""
from common import *
import collections, gzip, re
from data import identity_scan, Groups, write, norm, digest, flatten_gold, template_suffix, score_fp
from sklearn.feature_extraction.text import HashingVectorizer
import numpy as np
BLOBS = read(HERE/"pdf_blobs.json")
RAW_HASH={AD:"5fbf579a023e1068433f3115006da109145307cdd3e1b64346b92c959384ef36",REG:"9dd5f711e34861bdf9a98e05415355b522439e8658fcef763ef8d9b6b50cdc49"}
assert sha(INPUT/"DocFlow_R_Final_Execution_Evidence.zip")=="b7b869dea6e5033bb42fb576042eeec9c7af156ce70b2cdd58f3254a39143cef"
def rows(c):
    p=WORK/"inputs"/c/"dataset.jsonl.gz"
    assert sha(p)==RAW_HASH[c]
    with gzip.open(p,"rt",encoding="utf8") as f:
        for line in f: yield json.loads(line)
def org(name):
    # File-derived group used only to split/audit. Neither name nor group is a predictor.
    return digest(re.sub(r"[^a-z0-9]","",norm(name.split("_",2)[1])))[:16]
def material(row,c):
    pages=[]
    for page in row["ocr"]["pages"]:
        words=[]
        for tok in page.get("tokens",[]):
            s=tok.get("text","").strip(); b=tok.get("bbox",[])
            if s and len(b)==5: words.append([s,[max(0,min(1000,round(1000*v))) for v in b[1:]],tok.get("segments") or []])
        pages.append(words)
    return pages
def blind():
    groups, counts, fresh, strict, orgs = {}, {}, {}, [], {}
    for c in (AD,REG):
        rec={}
        for row in rows(c):
            item=identity_scan({"filename":row["filename"],"ocr":row["ocr"]},c)
            item["blob"]=BLOBS[c]["files"][item["name"]]
            rec[item["id"]]=item
        ids=sorted(rec); dup=Groups(ids); seen={}
        for i in ids:
            v=rec[i]
            for k in (("pdf",v["blob"]),("text",v["text_digest"])):
                if k in seen: dup.join(i,seen[k])
                else: seen[k]=i
        X=HashingVectorizer(n_features=2**18,alternate_sign=False,ngram_range=(2,3),dtype=np.float32,norm="l2").transform(rec[i]["text"] for i in ids)
        for start in range(0,len(ids),80):
            mat=(X[start:start+80]@X.T).tocoo()
            for a,b,s in zip(mat.row,mat.col,mat.data):
                a+=start
                if a>=b or s<.975: continue
                u,v=rec[ids[a]],rec[ids[b]]
                if min(u["count"],v["count"])>=.92*max(1,u["count"],v["count"]): dup.join(ids[a],ids[b])
        old={i for i in ids if i in REGISTRY}
        assert len(old)==sum(v["corpus"]==c for v in REGISTRY.values())
        for i in old: assert REGISTRY[i]["text_digest"]==rec[i]["text_digest"]
        used={dup.root(i) for i in old}
        eligible=[i for i in ids if i not in old and dup.root(i) not in used]
        chosen={}
        for i in sorted(eligible,key=lambda i:digest("DocFlow-R-CPU-independent-v2|"+i)): chosen.setdefault(dup.root(i),i)
        fresh[c]=sorted(chosen.values())
        counts[c]={"source":len(ids),"old_registry":len(old),"outside_registry":len(ids)-len(old),"overlap_with_previous_group":len(ids)-len(old)-len(eligible),"within_fresh_duplicates":len(eligible)-len(chosen),"fresh_unique":len(chosen)}
        for i in ids: groups[i]=dup.root(i)
        if c==REG:
            for i in ids: orgs[i]=org(rec[i]["name"])
            short=[i for i in fresh[c] if template_suffix(rec[i]["name"])=="Short-Form"]
            chosen_org={}
            for i in sorted(short,key=lambda i:digest("DocFlow-R-CPU12|"+i)):
                chosen_org.setdefault(orgs[i],i)
            tune=list(chosen_org.values())[:12]
            tune_orgs={orgs[i] for i in tune}
            held={t:sorted(i for i in fresh[c] if template_suffix(rec[i]["name"])==t and orgs[i] not in tune_orgs) for t in ("Short-Form","Amendment","Dissemination Report")}
            assert len(tune)==12
        else:
            training=[rec[i]["fp"] for i in old if REGISTRY[i]["role"] in ("fit","calibration","refresh","acquisition","dev")]
            strict=[i for i in fresh[c] if len(rec[i]["fp"])>=4 and max(score_fp(rec[i]["fp"],x) for x in training)<.55]
    result={"raw_hash":RAW_HASH,"counts":counts,"group":groups,"org":orgs,"fresh":fresh,"ad_low_overlap":strict,
        "registration_tune":tune,"registration_holdout":held,"org_split":"12 distinct normalized filename organization groups, all removed from fresh tests"}
    dump(HERE/"cohorts.json",result)
    print(counts,"registration", {k:len(v) for k,v in held.items()},"ad_low_overlap",len(strict),flush=True)
def emit(stage):
    r=read(HERE/"cohorts.json")
    if stage=="score":
        f=read(HERE/"freeze.json");assert all(sha(HERE/n)==h for n,h in f["sha256"].items()); assert (HERE/"development_gate.json").exists()
    previous=read(WORK/"previous"/"audit.json")["data"]
    verified=0
    for c in (AD,REG):
        testids=set(r["fresh"][AD]) if c==AD else set().union(*map(set,r["registration_holdout"].values()))
        for row in rows(c):
            i=digest(c+"\0"+row["filename"])[:24]; role=REGISTRY.get(i,{}).get("role")
            isdev=role in ("fit","refresh","dev","calibration")
            istune=i in r["registration_tune"]
            isoldscore=role=="final" and (c==AD or "utl" in REGISTRY[i]["cohorts"])
            if stage=="score" and not (i in testids or isoldscore): continue
            if stage=="development" and not (isdev or istune or isoldscore or i in testids):continue
            pages=material(row,c)
            if stage=="development":
                write(WORK/"store"/"ocr"/(i+".json"),{"id":i,"corpus":c,"pages":pages})
                if isdev:
                    p=WORK/"store"/"development_labels"/(i+".json");write(p,flatten_gold(row["annotations"],pages))
                    assert sha(p)==previous[i]["label_sha256"] and sha(WORK/"store"/"ocr"/(i+".json"))==previous[i]["ocr_sha256"]
                    verified+=1
                elif istune:
                    # Budget restricted to the two name fields. No other label is passed to fitting.
                    selected=[(k,v) for k,v in row["annotations"] if isinstance(k,str) and k in NAME_KEYS]
                    write(WORK/"store"/"tune_labels"/(i+".json"),flatten_gold(selected,pages))
            else:
                write(WORK/"store"/"secondary_score_labels"/(i+".json"),flatten_gold(row["annotations"],pages))
    if stage=="development": assert verified==len(previous)==293
    print(stage,"complete",verified,flush=True)
if __name__=="__main__":
    if sys.argv[1]=="blind": blind(); emit("development")
    else: emit("score")
