"""Exploratory CPU sparse linear tagger for ad table cells, trained only on the original fit 80."""
from common import *
from fields import center, box_union, val, heuristic, slots, doc_score
from row_assignment import estimate, regroup, signature, RowScorer
from template_route import landmarks,choose
from collections import defaultdict,Counter
from statistics import median
import re,time,datetime
import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier
from scipy.sparse import vstack
from data import norm
HASHER=FeatureHasher(n_features=2**16,input_type="string",alternate_sign=True)
date=re.compile(r"\d{1,4}[-/.]\d{1,2}")
price=re.compile(r"\$|\d[,.]\d\d(?:\D|$)")
def shape(s):
    t=re.sub("[A-Z]","A",s);t=re.sub("[a-z]","a",t);t=re.sub("[0-9]","9",t)
    return re.sub(r"(.)\1{2,}",r"\1\1",t)[:18]
def matrix(doc):
    features=[];pos=[]
    for page,words in enumerate(doc["pages"]):
        text=[v[0] for v in words]; normed=[norm(x) for x in text];shapes=[shape(t) for t in text]
        xy=[center(v[1]) for v in words]
        bands=defaultdict(list)
        for j,(x,y) in enumerate(xy):bands[int(y//9)].append(j)
        for j,(x,y) in enumerate(xy):
            pos.append((page,j));t=normed[j]; shp=shapes[j]
            xb=int(x//35);yb=int(y//45)
            f=["bias","w"+t,"s"+shp,f"x{xb}",f"y{yb}",f"xy{xb}:{yb}",f"X{int(x//90)}Y{int(y//95)}",
               f"xs{xb}:{shp}",f"ys{yb}:{shp}",f"xw{int(x//80)}:{t}",f"yw{int(y//100)}:{t}",
               f"p{min(page,2)}",f"xp{xb}:{min(page,2)}",f"h{min(22,int((words[j][1][3]-words[j][1][1])//2))}",
               f"d{bool(date.search(t))}x{xb}",f"a{bool(price.search(t))}x{xb}"]
            for step in (-2,-1,1,2):
                a=j+step
                if 0<=a<len(text):
                    dx=xy[a][0]-x;dy=xy[a][1]-y
                    f.extend([f"{step}w{normed[a]}",f"{step}s{shapes[a]}",f"{step}xs{int(x//85)}{shapes[a]}",
                           f"{step}pair{shp}|{shapes[a]}",f"{step}gap{int(np.clip(dx//15,-8,8))},{int(np.clip(dy//7,-4,4))}"])
            nearby=[u for band in (int(y//9)-1,int(y//9),int(y//9)+1) for u in bands[band] if abs(xy[u][1]-y)<=8]
            line=(min(3,sum(bool(date.search(text[u])) for u in nearby)),min(3,sum(bool(price.search(text[u])) for u in nearby)),min(8,len(nearby)//3))
            f.extend([f"row{line}",f"rowx{line}{int(x//80)}",f"rows{line}{shp}",f"roww{line[:2]}{t}"])
            features.append(f)
    return (HASHER.transform(features) if features else None),pos
def labels(g):
    tags={}
    for row in g["rows"]:
        for k,v in row.items():
            if k not in ROW:continue
            last=-2
            for j in sorted(v["words"]):
                tag=("I" if j==last+1 else "B")+":"+k
                tags.setdefault((v["page"],j),tag)
                last=j
    return tags
def train():
    ids=sorted(i for i,m in REGISTRY.items() if m["corpus"]==AD and m["role"]=="fit")
    xs=[];ys=[];clock=time.perf_counter();nrows=0
    for i in ids:
        mat,pos=matrix(document(i)); g=fit_gold(i);tags=labels(g);nrows+=len(g["rows"])
        if mat is not None:xs.append(mat);ys.extend(tags.get(q,"O") for q in pos)
    X=vstack(xs,format="csr"); y=np.array(ys)
    estimator=SGDClassifier(loss="log_loss",alpha=.000018,max_iter=30,tol=.0003,random_state=17,average=True,n_jobs=1)
    estimator.fit(X,y,sample_weight=np.where(y=="O",.70,1.0))
    np.savez_compressed(HERE/"cpu_table_weights.npz",classes=estimator.classes_,coef=estimator.coef_.astype(np.float32),intercept=estimator.intercept_.astype(np.float32))
    dump(HERE/"cpu_table_training.json",{"ids":ids,"documents":len(ids),"gold_rows":nrows,"tokens":len(y),"tag_counts":dict(Counter(ys)),"iterations":int(estimator.n_iter_),"wall_seconds":time.perf_counter()-clock,"device":"CPU","training_input":"fixed OCR, original fit labels, no neural prediction or extra labels","gpu_operations":0})
    dump(HERE/"table_freeze.json",{"timestamp_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"sha256":{n:sha(HERE/n) for n in ("cpu_table_reader.py","cpu_table_weights.npz","cpu_table_training.json","parameters.json","landmarks.json","routing_freeze.json")},"exposure":"Hypothesis chosen after aggregate 141-document heuristic result (no row-assignment effect) and established original/development results. Test annotations not used for fitting or hyperparameter selection. All outcomes are exploratory.","comparisons":"fixed heuristic vs CPU BIO reader with 10-unit geometry grouping; cell-preserving layout assignment vs same BIO spans; replacing frozen neural rows on old strict cohort as a separate transfer check","seed":17})
def cell_spans(doc,model):
    X,pos=matrix(doc)
    if X is None:return []
    logits=np.asarray(X@model["coef"].T)+model["intercept"];win=logits.argmax(axis=1);scores=1/(1+np.exp(-np.clip(logits.max(axis=1),-40,40)))
    spans=[];current=None
    for (page,j),idx,conf in zip(pos,win,scores):
        tag=model["classes"][idx]
        if tag=="O":current=None;continue
        prefix,k=tag.split(":");ww=doc["pages"][page]; xx,yy=center(ww[j][1])
        extend=(prefix=="I" and current is not None and current["k"]==k and current["page"]==page and current["ii"][-1]==j-1 and abs(yy-center(ww[j-1][1])[1])<19)
        if not extend:
            current={"page":page,"k":k,"ii":[],"prob":[]};spans.append(current)
        current["ii"].append(j);current["prob"].append(float(conf))
    out=[]
    for span in spans:
        p=span["page"]; ids=span["ii"];ww=doc["pages"][p]
        text=" ".join(ww[j][0] for j in ids)
        out.append((span["k"],val(text,box_union([ww[j][1] for j in ids]),p,ids,float(np.mean(span["prob"])))))
    return out
def form_rows(base,spans):
    p={s:v for s,v in base.items() if s.startswith("-1:")}
    group=[]
    for k,v in sorted(spans,key=lambda kv:(kv[1]["page"],center(kv[1]["box"])[1],center(kv[1]["box"])[0])):
        y=center(v["box"])[1]
        options=[(abs(y-median(r["ys"])),n) for n,r in enumerate(group) if r["p"]==v["page"] and k not in r["v"] and abs(y-median(r["ys"]))<=10]
        if options: pos=min(options)[1]
        else:pos=len(group);group.append({"p":v["page"],"ys":[],"v":{}})
        group[pos]["v"][k]=v;group[pos]["ys"].append(y)
    for n,r in enumerate(group):
        for k,v in r["v"].items():p[f"{n}:{k}"]=v
    return p
def apply():
    f=read(HERE/"table_freeze.json");assert all(sha(HERE/n)==h for n,h in f["sha256"].items())
    model=dict(np.load(HERE/"cpu_table_weights.npz",allow_pickle=False));co=read(HERE/"cohorts.json");refs=read(HERE/"landmarks.json"); offsets=read(HERE/"parameters.json")["row_offsets"]
    ids={i:"fresh" for i in co["fresh"][AD]}
    for i,m in REGISTRY.items():
        if m["corpus"]!=AD:continue
        if m["role"] in ("dev","calibration","refresh"):ids[i]="dev" if m["role"]=="dev" else "supplement"
        elif m["role"]=="final" and "utl" in m["cohorts"]:ids[i]="strict"
    with (HERE/"cpu_table_runs.jsonl").open("w") as stream:
        for i,split in sorted(ids.items()):
            d=document(i);isdev=split in ("dev","supplement")
            gold=fit_gold(i) if isdev else read(WORK/"store"/"secondary_score_labels"/(i+".json"))
            ss=slots(d); raw=heuristic(d,ss); scorer=RowScorer(gold)
            t=time.perf_counter();spans=cell_spans(d,model); mixed=form_rows(raw,spans); route,_,_=choose(landmarks(d),refs);aligned=regroup(mixed,route,offsets,"layout_offsets");elapsed=time.perf_counter()-t
            assert signature(mixed)==signature(aligned)
            scores={k:scorer.score(v) for k,v in (("heuristic",raw),("cpu_spans",mixed),("cpu_aligned",aligned))}
            # Fixed schema of scalar slots; new reader can emit free-form rows rather than fixed heuristic proposal slots.
            if split=="strict":
                for s in SEEDS:
                    neural=frozen_pred(AD,i,s); hybrid={key:v for key,v in neural.items() if key.startswith("-1:")};hybrid.update({key:v for key,v in aligned.items() if not key.startswith("-1:")})
                    scores["neural"+str(s)]=scorer.score(neural);scores["neural_scalars_cpu_rows"+str(s)]=scorer.score(hybrid)
            if split=="dev":
                local=[s for s in ss if s["row"]<0]+[{"row":int(sid.split(":")[0]),"key":sid.split(":")[1],"sid":sid} for sid in aligned if not sid.startswith("-1:")]
                original=doc_score(d,local,aligned,gold)
                assert original["weighted_errors"]==scores["cpu_aligned"]["weighted_errors"]
            stream.write(json.dumps({"id":i,"split":split,"seconds":elapsed,"scores":scores},separators=(",",":"))+"\n")
    print("CPU table evaluation",len(ids),flush=True)
if __name__=="__main__":
    if sys.argv[1]=="train":train()
    else:apply()
