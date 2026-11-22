from tagger import *
import re,bisect,gzip,pickle
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.optimize import linear_sum_assignment
from run_study import iou

KEYS=("sub_amount","program_desc")
GRID_C=(.1,1.,10.);GRID_T=(.35,.50,.65)
HEADER=re.compile(r"\b(?:program|description|channel|unit cost|air time|start date|end date|daypart|rate)\b",re.I)
FOOT=re.compile(r"\b(?:grand total|gross total|net total|subtotal|total amount|total cost|amount due|commission|terms and conditions)\b",re.I)
MONEY=re.compile(r"^(?:\$\s*)?\(?-?\d[\d,]*(?:\.\d{2})\)?$|^\$\s*\d[\d,]*$")
def geom(v):return center(v["box"])
def proposals(i,p):
    d=doc(i);rr=table(p);cand=[];lookup={};new_n=max(rr,default=-1)+1
    ys=defaultdict(list);xs=defaultdict(list)
    for n,row in rr.items():
        byp=defaultdict(list)
        for k,v in row.items():
            if not v.get("box"):continue
            x,y=geom(v);byp[v["page"]].append(y);xs[v["page"],k].append(x)
        for page,yy in byp.items():ys[page].append((float(np.median(yy)),n))
    def add(k,v,n,old,lines,body,header,footer):
        if not v.get("box") or not v.get("words"):return
        iden=(k,v["page"],tuple(v["words"]))
        if iden in lookup:
            if old and not cand[lookup[iden]]["old"]:raise ValueError("origin order")
            return
        x,y=geom(v);cxs=xs[v["page"],k]
        z=float(np.median(cxs)) if cxs else (820 if k==KEYS[0] else 320)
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
        desc=xs[page,"program_desc"]; dx=float(np.median(desc)) if desc else 310.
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
def assignment(cands,g):
    y=np.zeros(len(cands),dtype=np.int8);records={}
    for k in KEYS:
        a=[(j,c) for j,c in enumerate(cands) if c["k"]==k]
        b=[r[k] for r in g["rows"] if k in r]
        if not a or not b:
            records[k]=[len(b),sum(bool(v.get("box")) for v in b),0,0];continue
        cache={};eq=np.zeros((len(a),len(b)));sp=np.zeros_like(eq)
        for jj,(j,c) in enumerate(a):
            v=c["v"];box=[x/1000 for x in v["box"]]
            for h,gt in enumerate(b):
                pair=(v["text"],gt["text"])
                if pair not in cache:cache[pair]=match(k,pair[0],[gt],AD)
                if cache[pair]:
                    eq[jj,h]=1
                    if gt.get("box") and gt["page"]==v["page"]:
                        overlap=iou(box,gt["box"])
                        if overlap>=.30:sp[jj,h]=1+overlap/(max(len(a),len(b))+1)
        ix,iy=linear_sum_assignment(-eq);text_n=int(eq[ix,iy].sum())
        ix,iy=linear_sum_assignment(-sp)
        for jj,h in zip(ix,iy):
            if sp[jj,h]>0:y[a[jj][0]]=1
        records[k]=[len(b),sum(bool(v.get("box")) for v in b),text_n,int((sp[ix,iy]>0).sum())]
    return y,records
@lru_cache(maxsize=100)
def cached_candidates(mask,i):
    p=ROOT/"cache/candidates"/mask/(i+".pkl.gz")
    if p.exists():
        with gzip.open(p,"rb") as f:return pickle.load(f)
    raw=cached_base(mask,i);cs=proposals(i,raw);labels,support=assignment(cs,gold(i))
    _,orig=assignment([c for c in cs if c["old"]],gold(i))
    data=(cs,labels,support,orig);p.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(p,"wb") as f:pickle.dump(data,f,protocol=4)
    return data
def fitted(mask,C):
    X=[];y=[]
    for i in group_ids(AD_FIT,tuple(map(int,mask))):
        cs,lab,_,_=cached_candidates(mask,i);X.extend(c["f"] for c in cs);y.extend(lab)
    m=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=300,random_state=17))
    m.fit(X,y);return m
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
def one_mask(a):
    mask,evalfold=a;op=ROOT/"results"/("cells_grid_"+mask+".json")
    if op.exists():return
    ms={C:fitted(mask,C) for C in GRID_C};records=[]
    for i in group_ids(AD_FIT,evalfold):
        cs,_,reach,orig=cached_candidates(mask,i);raw=cached_base(mask,i);sc=scorer(i);tmpl,off=incoming(mask,i)
        memo={}
        def measure(p):
            sig=tuple(sorted((sid,v["text"],tuple(v.get("words") or [])) for sid,v in p.items() if v["text"]))
            if sig not in memo:memo[sig]=sc.score(regroup(p,tmpl,off,"layout_offsets"))
            return memo[sig]
        stats={"C00":measure(raw),"C10":measure(dispatch(raw,cs,[],0,"C10"))}
        for C in GRID_C:
            probs=ms[C].predict_proba([c["f"] for c in cs])[:,1] if cs else []
            for threshold in GRID_T:
                arms=("C11",) if len(mask)==2 else ("C01","C11","amount","desc")
                for arm in arms:
                    keys=(KEYS[0],) if arm=="amount" else (KEYS[1],) if arm=="desc" else KEYS
                    pp=dispatch(raw,cs,probs,threshold,arm,keys);stats[f"{arm}/{C}/{threshold}"]=measure(pp)
        records.append(dict(id=i,fold=fold(i),reach=reach,original_reach=orig,stats=stats))
    save(op,records)
def pick(records):
    return min(itertools.product(GRID_C,GRID_T),key=lambda q:np.mean([r["stats"][f"C11/{q[0]}/{q[1]}"]["loss"] for r in records]))
def run():
    start=clock();jobs=[(mid(x),set(FOLDS)-set(x)) for n in (3,2) for x in itertools.combinations(FOLDS,n)]
    with ProcessPoolExecutor(max_workers=2) as ex:list(ex.map(one_mask,jobs))
    out=[];all_outer=[]
    for f in FOLDS:
        outer=set(FOLDS)-{f};inner=[]
        for j in outer:inner.extend(r for r in jread(ROOT/"results"/("cells_grid_"+mid(outer-{j})+".json")) if r["fold"]==j)
        C,T=pick(inner)
        for r in jread(ROOT/"results"/("cells_grid_"+mid(outer)+".json")):
            all_outer.append(r);s=r["stats"]
            out.append(dict(id=r["id"],fold=f,C=C,T=T,reach=r["reach"],original_reach=r["original_reach"],scores={k:s[k] if k in ("C00","C10") else s[f"{k}/{C}/{T}"] for k in ("C00","C10","C01","C11","amount","desc")}))
    C,T=pick(all_outer)
    from joblib import dump
    dump(fitted("1234",C),ROOT/"models/cell_selector.joblib")
    stream(ROOT/"results/cell_oof.jsonl",out)
    save(ROOT/"results/cell_summary.json",dict(C=C,T=T,means={k:float(np.mean([r["scores"][k]["loss"] for r in out])) for k in out[0]["scores"]},documents=len(out),wall_seconds=clock()-start))
    print("cells complete",C,T,flush=True)
if __name__=="__main__":run()
