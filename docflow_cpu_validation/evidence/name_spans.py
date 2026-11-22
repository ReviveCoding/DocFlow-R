"""Header-relative OCR-only name spans. Predictors receive OCR alone, never source filenames."""
from common import *
from fields import val, box_union, match, center
from collections import defaultdict, Counter
from statistics import median
import re
def clean(t): return re.sub(r"[^a-z0-9]","",t.casefold())
def make_value(words,ids):
    ids=list(dict.fromkeys(ids))
    if not ids or not any(re.search("[a-zA-Z]",words[j][0]) for j in ids): return None
    text=" ".join(words[j][0] for j in ids).strip()
    if len(text)<2 or len(text)>650: return None
    return val(text,box_union([words[j][1] for j in ids]),0,ids)
def template(words):
    t=" ".join(clean(w[0]) for w in words[:125])
    t=re.sub(r" +"," ",t)
    if re.search(r"dissemination report",t):return "dissemination"
    if re.search(r"amendment to|amendment exhibit|amendment",t):return "amendment"
    if re.search(r"short form registration|shortform registration",t):return "short"
    return "other"
def candidates(doc):
    if not doc["pages"] or not doc["pages"][0]:return "other",{}
    w=doc["pages"][0]; n=len(w)
    norm=[clean(z[0]) for z in w]; coords=[center(z[1]) for z in w]
    t=template(w)
    out=defaultdict(dict)
    def get_lines(ix):
        groups=[]
        for j in sorted(ix,key=lambda j:(coords[j][1],coords[j][0])):
            if groups and abs(coords[j][1]-median(coords[v][1] for v in groups[-1]))<=6.5:
                groups[-1].append(j)
            else:groups.append([j])
        return [sorted(g,key=lambda j:coords[j][0]) for g in groups]
    def collect(k,family,ax,ay,xlo,xhi,ylo,yhi,skip=(),inline=False):
        selected=[j for j,(x,y) in enumerate(coords) if xlo<=x<xhi and ay+ylo<=y<=ay+yhi and j not in skip]
        lines=get_lines(selected)
        valid=[]
        for line in lines:
            while line and (norm[line[0]] in {"name","address"} or (not norm[line[0]] and w[line[0]][0] not in {"(","&"})):line=line[1:]
            while line and w[line[-1]][0].strip() in {":","_","|"}:line=line[:-1]
            if line and re.fullmatch(r"\d{1,2}[.)]",w[line[0]][0].strip()): break
            if line and " ".join(norm[j] for j in line[:3]) in {"name of foreign","name of registrant"}: break
            if line and any(re.search(r"[A-Za-z]{2}",w[j][0]) for j in line): valid.append(line)
        if not valid:return
        for rep,ls in (("line",valid[:1]),("two",valid[:2]),("all",valid)):
            ids=[j for group in ls for j in group]
            v=make_value(w,ids)
            if v:out[k][family+"."+rep]=v
        first=valid[0]
        cut=next((j for j,idx in enumerate(first) if w[idx][0].strip() in {";","|"}),len(first))
        v=make_value(w,first[:cut])
        if v:out[k][family+".first"]=v
    for j,s in enumerate(norm):
        x,y=coords[j]
        prev=norm[max(0,j-11):j]; pp=norm[max(0,j-4):j]
        if t=="short":
            if s=="name" and x<400 and 175<y<610 and "1" in pp[-2:] and any(a.startswith("registrat") for a in norm[j+1:j+10]):
                rx=next((coords[h][0] for h in range(j+1,min(n,j+12)) if norm[h]=="2"),510)
                collect(NAME_KEYS[0],"person",x,y,max(0,x-70),max(x+90,min(610,rx-4)),5,50)
            if s.startswith("registrant") and "address" in prev and "primary" in pp and 300<y<860:
                right=[w[h][1][0] for h in range(j+1,min(n,j+32)) if norm[h]=="address" and coords[h][0]>350 and abs(coords[h][1]-y)<50]
                split=max(310,min(660,min(right,default=490)))
                collect(NAME_KEYS[0],"primary",x,y,26,split-3,4,60)
            if s.startswith("princip") and "foreign" in pp and ("list" in prev or "every" in pp) and 410<y<935:
                ys=[coords[h][1] for h in range(j+1,n) if norm[h]=="describe" and coords[h][1]>y+12 and coords[h][0]<330]
                # Stop before the following question; exclude margin stamps when possible.
                end=min(83,min(ys,default=y+83)-y-5)
                collect(NAME_KEYS[1],"foreign",x,y,25,960,5,end)
                collect(NAME_KEYS[1],"foreign_narrow",x,y,35,790,5,end)
        elif t in ("amendment","dissemination"):
            k=NAME_KEYS[0] if s.startswith("registrant") else NAME_KEYS[1] if s.startswith("princip") else None
            if k is None or "name" not in pp or y<170:continue
            if k==NAME_KEYS[1] and "foreign" not in pp:continue
            if t=="amendment":
                # The older single-column form often places the value to the right of its heading.
                right=w[j][1][2]
                for h in range(j+1,min(n,j+5)):
                    if w[h][0] in {"(",")"} or norm[h] in {"or","agent"}:
                        if abs(coords[h][1]-y)<12:right=max(right,w[h][1][2])
                    else:break
                collect(k,"inline",x,y,right+3,950,-10,9)
                collect(k,"below",x,y,55,950,6,31)
            else:
                if k==NAME_KEYS[0]: collect(k,"below",x,y,40,650,5,44)
                else: collect(k,"below",x,y,490,960,18,66)
    return t,dict(out)
DEFAULT={"short":{NAME_KEYS[0]:"primary.line", NAME_KEYS[1]:"foreign_narrow.line"},
         "amendment":{k:"inline.line" for k in NAME_KEYS},"dissemination":{k:"below.line" for k in NAME_KEYS},"other":{}}
def train(ids,extra):
    # Choose a candidate family on its own form type and field. Penalize added answers
    # when gold is absent. Prioritize the fixed rule on ties; abstain is a candidate.
    ids=list(ids)+list(extra)
    group=defaultdict(list)
    for i in ids:
        doc=document(i); typ,cand=candidates(doc)
        g=tune_gold(i) if i in extra else fit_gold(i)
        for k in NAME_KEYS: group[typ,k].append((i,cand.get(k,{}),g["single"].get(k,[])))
    model={t:dict(v) for t,v in DEFAULT.items()}
    support={}
    for (t,k),items in sorted(group.items()):
        if t=="other":continue
        prior=DEFAULT.get(t,{}).get(k,"abstain")
        opts=sorted({tag for i,c,g in items for tag in c}|{"abstain",prior})
        def utility(tag):
            correct=false=0
            for _,c,g in items:
                v=c.get(tag)
                if v:
                    correct+=bool(g) and match(k,v["text"],g,REG)
                    false+=not bool(g)
            return int(correct-false),int(correct)
        best=max(opts,key=lambda tag:(utility(tag),tag==prior,tag=="abstain",-opts.index(tag)))
        model[t][k]=best
        support[t+"|"+k]={"docs":len(items),"positive":sum(bool(g) for _,c,g in items),"winner":best,"scores":{tag:utility(tag) for tag in opts}}
    return model,support
def overlay(base,t,candidates_dict,choices):
    out=base.copy()
    for k in NAME_KEYS:
        tag=choices.get(t,{}).get(k)
        v=candidates_dict.get(k,{}).get(tag)
        if v:out["-1:"+k]=v
    return out
def gate_fit(ids,choices):
    cache=defaultdict(list)
    for i in ids:
        seq=[a for a in ("oof0","oof1","oof2") if f"results/predictions/{REG}-17-{a}/{i}.json" in ARCHIVE.NameToInfo]
        assert len(seq)==1
        base=packed(f"results/predictions/{REG}-17-{seq[0]}/{i}.json")
        typ,opts=candidates(document(i)); g=fit_gold(i)
        for k in NAME_KEYS:
            orig=base.get("-1:"+k,val()); cand=opts.get(k,{}).get(choices.get(typ,{}).get(k))
            if cand is None:continue
            gold=g["single"].get(k,[])
            def loss(v):
                txt=v["text"].strip()
                return int(bool(txt)!=bool(gold) or (bool(gold) and not match(k,txt,gold,REG)))
            cache[typ,k].append((bool(orig["text"].strip()),loss(orig)-loss(cand)))
    guards={}; log={}
    for typ in ("amendment","dissemination","other"):
        guards[typ]={}
        for k in NAME_KEYS:
            rows=cache[typ,k]
            gains={"off":0,"missing":sum(g for b,g in rows if not b),"replace":sum(g for b,g in rows)}
            winning=max(gains,key=lambda f:(gains[f],f=="off",f=="missing"))
            guards[typ][k]=winning if gains[winning]>=3 else "off"
            log[typ+"|"+k]={"eligible":len(rows),"net_correct":gains,"gate":guards[typ][k]}
    guards["short"]={k:"replace" for k in NAME_KEYS}
    return guards,log
def guarded(base,t,c,choices,gates):
    out=base.copy()
    for k in NAME_KEYS:
        policy=gates.get(t,{}).get(k,"off")
        v=c.get(k,{}).get(choices.get(t,{}).get(k))
        if v and (policy=="replace" or (policy=="missing" and not base.get("-1:"+k,{}).get("text","").strip())):
            out["-1:"+k]=v
    return out
