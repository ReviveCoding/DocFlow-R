from base import *
import re
from name_spans import candidates,DEFAULT,guarded,make_value,clean

K=NAME_KEYS[1]; SK=NAME_KEYS[0]
GAPS=(1.25,1.75,2.25)
@lru_cache(maxsize=120)
def inputs(i):
    d=doc(i);t,c=candidates(d)
    return t,c,basic(i)
def pick_tag(ids,k,t):
    base=DEFAULT.get(t,{}).get(k,"abstain")
    rows=[(inputs(i)[1].get(k,{}),gold(i)["single"].get(k,[])) for i in ids if inputs(i)[0]==t]
    tags=sorted({tag for c,_ in rows for tag in c}|{base,"abstain"})
    def util(tag):
        ok=fp=0
        for opts,g in rows:
            v=opts.get(tag)
            if v:ok+=int(bool(g) and match(k,v["text"],g,REG));fp+=int(not g)
        return (ok-fp,ok,tag==base,tag=="abstain",-tags.index(tag))
    return max(tags,key=util)
def blank_supported(d,typ,opts,v):
    if typ!="short":return False
    if v and re.fullmatch(r"(?:n\s*[/ .-]?\s*a|none|not applicable|no foreign principals?)\s*[.;]?",v["text"].strip(),re.I):return True
    ww=d["pages"][0] if d["pages"] else []
    for j,w in enumerate(ww):
        text=re.sub("[^a-z]","",w[0].lower()); y=center(w[1])[1]
        if not (text.startswith("princip") and 410<y<935):continue
        prev=" ".join(x[0].lower() for x in ww[max(0,j-8):j])
        if "foreign" not in prev or not ("list" in prev or "every" in prev):continue
        nxt=[center(a[1])[1] for a in ww[j+1:] if clean(a[0])=="describe" and center(a[1])[1]>y+12 and center(a[1])[0]<330]
        if not nxt: continue
        live=[a for a in ww if 25<=center(a[1])[0]<960 and y+5<center(a[1])[1]<min(nxt)-5 and re.search("[a-zA-Z0-9]",a[0])]
        if not live:return True
    return False
def stopped(d,v,gap):
    if not v or not v.get("words"):return v
    ww=d["pages"][v["page"]];ids=v["words"]
    h=float(np.median([max(1,ww[j][1][3]-ww[j][1][1]) for j in ids]))
    keep=[];last=None
    for j in ids:
        b=ww[j][1]; y=center(b)[1];s=ww[j][0]
        if last is not None and (y-last>gap*h or (y>last+0.55*h and re.match(r"^\d{1,2}[.)]$",s))):break
        keep.append(j);last=y
    if len(keep)==len(ids) or not keep:return v
    out=make_value(ww,keep);out["page"]=v["page"];return out
def value(i,k,tag,arm,gap):
    t,opts,base=inputs(i);orig=base.get("-1:"+k,val())
    v=opts.get(k,{}).get(tag);chosen=v or orig
    if k==K and arm in ("N10","N11") and blank_supported(doc(i),t,opts,v):return val()
    if arm in ("N01","N11") and v:return stopped(doc(i),v,gap)
    return chosen
def confusion(k,v,g):
    truth=bool(g);pred=bool(v and v["text"].strip());tp=int(truth and pred and match(k,v["text"],g,REG))
    return [tp,int(pred)-tp,int(truth)-tp]
def f1(stat):
    tp,fp,fn=np.array(stat).sum(axis=0)
    return float(2*tp/(2*tp+fp+fn)) if (2*tp+fp+fn) else None
def work():
    start=clock();out=[];audit=[];other=[];coh=jread(ROOT/"design/design_metadata.json")
    for test in SHORT:
        tr=[i for i in SHORT if i!=test];aux=[i for i in REG_FIT if i not in coh["short_loo_exclude_from_auxiliary_fit"][test]]
        assert not {ROWINFO[i]["component"] for i in tr+aux}&{ROWINFO[test]["component"]}
        tag=pick_tag(tr+aux,K,"short")
        # Tune only on other organizations, refitting candidate-family selection on their complements.
        def merit(gap):
            stats=[];harm=0;retain=0
            for i in tr:
                aux_i=[j for j in aux if ROWINFO[j]["component"]!=ROWINFO[i]["component"]]
                inner=pick_tag([j for j in tr if j!=i]+aux_i,K,"short")
                g=gold(i)["single"].get(K,[]);a=value(i,K,inner,"N00",gap);b=value(i,K,inner,"N11",gap)
                sa=confusion(K,a,g);sb=confusion(K,b,g);stats.append(sb)
                harm+=int(sa[0] and not sb[0]);retain+=int(a["text"]==b["text"])
            return (f1(stats),-harm,retain,gap)
        gap=max(GAPS,key=merit)
        t,c,base=inputs(test);g=gold(test)["single"].get(K,[])
        audit.append(dict(id=test,organization=ROWINFO[test]["component"],choice=tag,gap=gap,short_training=tr,auxiliary_training=aux))
        for arm in ("N00","N10","N01","N11","N_line"):
            v=value(test,K,tag if arm!="N_line" else DEFAULT["short"][K],arm,gap)
            out.append(dict(id=test,cluster=ROWINFO[test]["component"],arm=arm,counts=confusion(K,v,g),text=v["text"],page=v["page"],words=v["words"],field=K))
        for k in NAME_KEYS:
            opts=c.get(k,{});gs=gold(test)["single"].get(k,[])
            other.append(dict(id=test,form=t,field=k,present=bool(gs),candidate_count=len(opts),reachable=any(confusion(k,v,gs)[0] for v in opts.values())))
    for held in FOLDS:
        tr=[i for i in REG_FIT if fold(i)!=held]
        for i in group_ids(REG_FIT,[held]):
            t,c,base=inputs(i)
            for k in NAME_KEYS:
                tag=pick_tag(tr,k,t);gs=gold(i)["single"].get(k,[]);v=value(i,k,tag,"N00",2.25)
                other.append(dict(id=i,form=t,field=k,present=bool(gs),candidate_count=len(c.get(k,{})),reachable=any(confusion(k,x,gs)[0] for x in c.get(k,{}).values()),counts=confusion(k,v,gs)))
    stream(ROOT/"results/reg_predictions.jsonl",out);save(ROOT/"results/reg_folds.json",audit);stream(ROOT/"results/reg_roles.jsonl",other)
    summary={a:dict(f1=f1([r["counts"] for r in out if r["arm"]==a]),counts=np.sum([r["counts"] for r in out if r["arm"]==a],axis=0).tolist()) for a in ("N00","N10","N01","N11","N_line")}
    save(ROOT/"results/reg_summary.json",dict(arms=summary,development_docs=len(SHORT),support_auxiliary=len(REG_FIT),wall_seconds=clock()-start,group_purges=sum(len(v) for v in coh["short_loo_exclude_from_auxiliary_fit"].values())))
    print(summary,flush=True)
if __name__=="__main__":work()
