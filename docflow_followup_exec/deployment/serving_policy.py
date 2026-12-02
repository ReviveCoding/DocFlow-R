from pathlib import Path
import json,re,bisect
from collections import defaultdict,Counter
from statistics import median
import numpy as np
from scipy.optimize import linear_sum_assignment
from data import AD, REG, ROW, ANCHORS, score_fp, norm
from fields import center, val, box_union
KEYS=("sub_amount","program_desc")
NAME_KEYS=("registrant_name","foreign_principle_name")
COLUMNS=("program_start_date","program_end_date","program_desc","channel")
K=NAME_KEYS[1]
HEADER=re.compile(r"\b(?:program|description|channel|unit cost|air time|start date|end date|daypart|rate)\b",re.I)
FOOT=re.compile(r"\b(?:grand total|gross total|net total|subtotal|total amount|total cost|amount due|commission|terms and conditions)\b",re.I)
MONEY=re.compile(r"^(?:\$\s*)?\(?-?\d[\d,]*(?:\.\d{2})\)?$|^\$\s*\d[\d,]*$")
def geom(v):return center(v["box"])

def proposals(i,p):
    d=i;rr=table(p);cand=[];lookup={};new_n=max(rr,default=-1)+1
    ys=defaultdict(list);xs=defaultdict(list)
    for n,row in rr.items():
        byp=defaultdict(list)
        for k,v in row.items():
            if not v.get("box"):continue
            x,y=geom(v);byp[v["page"]].append(y);xs[v["page"],k].append(x)
        for page,yy in byp.items():ys[page].append((float(np.median(yy)),n))
    x_medians = {key:float(np.median(values)) for key,values in xs.items()}
    def add(k,v,n,old,lines,body,header,footer):
        if not v.get("box") or not v.get("words"):return
        iden=(k,v["page"],tuple(v["words"]))
        if iden in lookup:
            if old and not cand[lookup[iden]]["old"]:raise ValueError("origin order")
            return
        x,y=geom(v)
        z=x_medians.get((v["page"],k), 820 if k==KEYS[0] else 320)
        txt=v["text"];baseconf=float(v["conf"]);near=min((abs(y-a) for a,_ in ys[v["page"]]),default=100)
        features=[float(k==KEYS[0]),float(old),baseconf,x/1000,y/1000,abs(x-z)/1000,min(near,150)/100,
                  len(v["words"])/12,(v["box"][2]-v["box"][0])/1000,(v["box"][3]-v["box"][1])/100,
                  float(body),float(header),float(footer),float(lines),float(bool(MONEY.fullmatch(txt.strip()))),
                  sum(c.isdigit() for c in txt)/max(1,len(txt)),sum(c.isalpha() for c in txt)/max(1,len(txt))]
        lookup[iden]=len(cand);cand.append(dict(k=k,v=v,n=n,old=old,f=features))
    for n,row in rr.items():
        for k in KEYS:
            if k in row:add(k,row[k],n,True,1,True,False,False)
    for page,w in enumerate(d["pages"]):
        if not w:continue
        order=sorted(range(len(w)),key=lambda j:(center(w[j][1])[1],center(w[j][1])[0]))
        lines=[]
        for j in order:
            x,y=center(w[j][1]);h=max(1,w[j][1][3]-w[j][1][1])
            if not lines or abs(lines[-1][0]-y)>max(3,min(7,h*.45)):lines.append([y,[]])
            lines[-1][1].append(j)
        lines=[(y,sorted(ids,key=lambda j:w[j][1][0])) for y,ids in lines]
        dx=x_medians.get((page,"program_desc"),310.)
        span_lo,span_hi=max(5,dx-145),min(965,dx+170)
        heads=[y for y,ids in lines if len(HEADER.findall(" ".join(w[j][0] for j in ids)))>=2]
        start=min(heads,default=min((a for a,n in ys[page]),default=180)-10)
        yvals=sorted(a for a,n in ys[page]); last=max(yvals,default=900)+32
        foot=[y for y,ids in lines if y>start+10 and FOOT.search(" ".join(w[j][0] for j in ids))]
        stop=min(foot,default=last)
        extra_rows={};desc_lines=[]
        def row(y):
            nonlocal new_n
            nearest=min(ys[page],key=lambda q:abs(q[0]-y),default=None)
            if nearest and abs(nearest[0]-y)<=13:return nearest[1]
            b=round(y/8)
            if b not in extra_rows:extra_rows[b]=new_n;new_n+=1
            return extra_rows[b]
        def vv(ids,conf):
            return val(" ".join(w[j][0] for j in ids),box_union([w[j][1] for j in ids]),page,ids,conf)
        for y,ids in lines:
            txt=" ".join(w[j][0] for j in ids);head=bool(HEADER.search(txt));footer=bool(FOOT.search(txt))
            body=start-2<=y<stop and not footer
            # Header-only and summary lines never enter the expanded pool.
            if not body or (head and len(HEADER.findall(txt))>=2):continue
            for m,j in enumerate(ids):
                if MONEY.fullmatch(w[j][0].strip()):
                    ij=[ids[m-1],j] if m and w[ids[m-1]][0].strip()=="$" else [j]
                    add(KEYS[0],vv(ij,.5),row(y),False,1,body,head,footer)
            sel=[j for j in ids if span_lo<=center(w[j][1])[0]<=span_hi and not MONEY.fullmatch(w[j][0].strip())]
            if sel and any(re.search("[A-Za-z]{2}",w[j][0]) for j in sel):
                desc_lines.append((y,sel,row(y)))
        for idx,(y,ids,n) in enumerate(desc_lines):
            joined=ids[:]
            add(KEYS[1],vv(joined,.5),n,False,1,True,False,False)
            for nlines in (2,3):
                kx=idx+nlines-1
                if kx>=len(desc_lines):break
                ly,ii,n2=desc_lines[kx]
                # A distinct anchored amount/date row is a hard description boundary.
                if ly-desc_lines[kx-1][0]>20 or (n2!=n and n2 in rr and any(k in rr[n2] for k in ("sub_amount","program_start_date"))):break
                joined=joined+ii;add(KEYS[1],vv(joined,.5),n,False,nlines,True,False,False)
    return cand

def dispatch(p,cs,probs,cut,arm,keys=KEYS):
    if arm=="C00":return p
    chosen={(c["n"],c["k"]):c for c in cs if c["old"] and c["k"] in keys}
    if arm=="C10":
        used={(c["k"],c["v"]["page"],j) for c in chosen.values() for j in c["v"]["words"]}
        for c in sorted([v for v in cs if not v["old"] and v["k"] in keys],key=lambda v:(v["f"][6],v["f"][5],v["n"])):
            iden=c["n"],c["k"];e={(c["k"],c["v"]["page"],j) for j in c["v"]["words"]}
            if iden not in chosen and not used.intersection(e):chosen[iden]=c;used.update(e)
    else:
        chosen={};by=defaultdict(list)
        for idx,c in enumerate(cs):
            if c["k"] in keys and (arm!="C01" or c["old"]) and probs[idx]>=cut:
                by[c["k"],c["v"]["page"]].append((c,float(probs[idx])))
        for (k,pg),rows in by.items():
            # One candidate per target row first. Then enforce nonoverlapping evidence.
            tops={}
            for c,score in rows:
                if c["n"] not in tops or score>tops[c["n"]][1]:tops[c["n"]]=(c,score)
            if k==KEYS[1]:
                seq=sorted(tops.values(),key=lambda r:max(r[0]["v"]["words"]))
                ends=[max(c["v"]["words"]) for c,s in seq];dp=[0.];take=[];prev=[]
                for j,(c,s) in enumerate(seq):
                    k0=bisect.bisect_left(ends,min(c["v"]["words"]),0,j)
                    win=dp[k0]+s>dp[-1];dp.append(dp[k0]+s if win else dp[-1]);take.append(win);prev.append(k0)
                j=len(seq)-1
                while j>=0:
                    if take[j]:
                        c=seq[j][0];chosen[c["n"],k]=c;j=prev[j]-1
                    else:j-=1
            else:
                used=set()
                for c,score in sorted(tops.values(),key=lambda r:-r[1]):
                    inds=set(c["v"]["words"])
                    if not inds&used:chosen[c["n"],k]=c;used.update(inds)
    if arm=="C10":out=p.copy()
    else:out={sid:v for sid,v in p.items() if sid.startswith("-1:") or sid.split(":",1)[1] not in keys}
    for (n,k),c in chosen.items():out[f"{n}:{k}"]=c["v"]
    return out
def table(p):
    rows={}
    for sid,v in p.items():
        n,key=sid.split(":",1); n=int(n)
        if n>=0 and v["text"].strip(): rows.setdefault(n,{})[key]=v
    return rows

def regroup(p, template, model, mode):
    result=p.copy()
    for key in COLUMNS:
        rows=table(result)
        pages=sorted({v["page"] for row in rows.values() for v in row.values() if v.get("box")})
        for page in pages:
            targets=[n for n,row in rows.items() if any(v["page"]==page and v.get("box") for v in row.values())]
            owners=[n for n in targets if key in rows[n] and rows[n][key]["page"]==page and rows[n][key].get("box")]
            if not owners: continue
            values=[rows[n][key] for n in owners]
            bounds=np.array([v["box"] for v in values],float)
            ys=(bounds[:,1]+bounds[:,3])/2
            costs=np.zeros((len(owners),len(targets)))
            src=np.asarray(owners)
            for j,target in enumerate(targets):
                refs=[(f,v) for f,v in rows[target].items() if f!=key and v.get("box") and v["page"]==page]
                if mode=="amount_anchor" and any(f=="sub_amount" for f,_ in refs):
                    refs=[(f,v) for f,v in refs if f=="sub_amount"]
                if not refs:
                    costs[:,j]=np.where(src==target,9.,10000.)
                else:
                    deltas=[]
                    for f,v in refs:
                        box=v["box"]; y=(box[1]+box[3])/2; off=0.
                        if mode in ("pooled_offsets","layout_offsets","amount_anchor"):
                            param=model.get(f"*|{key}|{f}",{}).get("median",0.)
                            off=model.get(f"{template}|{key}|{f}",{}).get("median",param) if mode=="layout_offsets" else param
                        if mode=="one_to_one_overlap":
                            overlap=np.maximum(0.,np.minimum(bounds[:,3],box[3])-np.maximum(bounds[:,1],box[1]))
                            h=np.maximum(1.,np.minimum(bounds[:,3]-bounds[:,1],box[3]-box[1]))
                            # Vertical overlap normalized by the shorter box; center distance breaks ties.
                            deltas.append(20*(1-overlap/h)+.25*np.abs(ys-y))
                        else: deltas.append(np.abs(ys-y-off))
                    costs[:,j]=np.median(np.stack(deltas),axis=0)
                costs[:,j]+=(src!=target)*5
            if mode=="greedy_height":
                edges=sorted((costs[a,b],a,b) for a in range(len(owners)) for b in range(len(targets)))
                used_a=set();used_b=set();pairs=[]
                for _,a,b in edges:
                    if a not in used_a and b not in used_b:
                        pairs.append((a,b));used_a.add(a);used_b.add(b)
                        if len(pairs)==len(owners):break
            else:
                aa,bb=linear_sum_assignment(costs);pairs=zip(aa,bb)
            for n in owners:result[f"{n}:{key}"]=val(page=page)
            for a,b in pairs: result[f"{targets[b]}:{key}"]=values[a]
    return result
def landmarks(doc):
    if not doc["pages"]:return set()
    out=set()
    for token,box,_ in doc["pages"][0]:
        word=re.sub("[^a-z]","",norm(token))
        if word in ANCHORS:
            x,y,X,Y=box
            out.add(f"{word}@{int((x+X)*.01)}:{int((y+Y)*.012)}")
    return out

def choose(fp,reference):
    if len(fp)<4:return "*",0.,None
    by={}
    for r in reference:
        sim=score_fp(fp,set(r["landmarks"]))
        by[r["template"]]=max(sim,by.get(r["template"],0))
    order=sorted(by,key=lambda k:(-by[k],k)); sim=by[order[0]]
    second=by[order[1]] if len(order)>1 else 0
    return (order[0] if sim>=.68 and sim-second>=.05 else "*"),sim,second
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

def guarded(base,t,c,choices,gates):
    out=base.copy()
    for k in NAME_KEYS:
        policy=gates.get(t,{}).get(k,"off")
        v=c.get(k,{}).get(choices.get(t,{}).get(k))
        if v and (policy=="replace" or (policy=="missing" and not base.get("-1:"+k,{}).get("text","").strip())):
            out["-1:"+k]=v
    return out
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

PARAM=json.loads((Path(__file__).parent/'serving_parameters.json').read_bytes())
def augment(doc,base,enhanced):
    if doc["corpus"]==AD:
        route,_,_=choose(landmarks(doc),PARAM["landmarks"])
        if enhanced:
            cs=proposals(doc,base)
            if cs:
                X=np.asarray([c["f"] for c in cs])
                z=(X-np.asarray(PARAM["mean"]))/np.asarray(PARAM["scale"])
                scores=1/(1+np.exp(-np.clip(z@np.asarray(PARAM["coef"])+PARAM["intercept"],-700,700)))
            else:scores=[]
            base=dispatch(base,cs,scores,PARAM["T"],"C11")
        return regroup(base,route,PARAM["row_offsets"],"layout_offsets")
    typ,opts=candidates(doc)
    result=guarded(base,typ,opts,PARAM["adapt"],PARAM["gate"])
    if enhanced and typ=="short":
        cand=opts.get(K,{}).get(PARAM["short_tag"]);sid="-1:"+K
        if blank_supported(doc,typ,opts,cand):result[sid]=val()
        elif cand:result[sid]=stopped(doc,cand,PARAM["gap"])
    return result
def with_review_protection(doc,pred,reviewed,enhanced):
    out=augment(doc,pred,enhanced)
    for sid in reviewed:
        if out.get(sid)==pred.get(sid):continue
        prefix,key=sid.split(":",1)
        if prefix=="-1":out[sid]=pred[sid];continue
        touched=[s for s in out if s.split(":",1)[1]==key and not s.startswith("-1:")]
        for s in touched:del out[s]
        out.update({s:v for s,v in pred.items() if s.split(":",1)[1]==key and not s.startswith("-1:")})
    return out
