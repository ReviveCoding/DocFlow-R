"""OCR-only edit policies. Coordinates follow DocFlow's 0..1000 convention."""
import re
from collections import defaultdict
from statistics import median
import numpy as np

DESC="program_desc"
REG="registrant_name"
CLIENT="foreign_principle_name"
ANCHORS=("sub_amount","program_start_date","program_end_date","channel")
FOOT=re.compile(r"grand total|subtotal|amount due|terms and conditions|unit cost|program description",re.I)
ADDRESS=re.compile(r"^address$|^registration$|^telephone$|^signature$|^zip$",re.I)
MONEY=re.compile(r"^\$|^\d[\d,]*\.\d\d$")
def xy(v):
    b=v['box'];return (b[0]+b[2])/2,(b[1]+b[3])/2
def wordval(d,pg,ids,conf=.5):
    w=d['pages'][pg];ids=list(dict.fromkeys(ids))
    if not ids:return {}
    boxes=[w[j][1] for j in ids]
    return dict(text=' '.join(w[j][0] for j in ids),page=pg,box=[min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)],words=ids,conf=conf)
def sig(v):return (v.get('page',-1),tuple(v.get('words',[])))
def tokens(v):return {(v['page'],j) for j in v.get('words',[])}
def table(p):
    out=defaultdict(dict)
    for sid,v in p.items():
        n,k=sid.split(':')
        if n!='-1' and v.get('text','').strip():out[int(n)][k]=v
    return dict(out)
def ys(row):return median(xy(v)[1] for v in row.values())
def aligned(cr,rr):
    a={i:set().union(*(tokens(v) for k,v in r.items() if k in ANCHORS)) for i,r in cr.items()}
    b={i:set().union(*(tokens(v) for k,v in r.items() if k in ANCHORS)) for i,r in rr.items()}
    def best(A,B):
        result={}
        for i,u in A.items():
            vals=sorted(((len(u&v),j) for j,v in B.items() if u&v),reverse=True)
            if vals and (len(vals)==1 or vals[0][0]>vals[1][0]):result[i]=vals[0][1]
        return result
    ab,ba=best(a,b),best(b,a);matched={i:j for i,j in ab.items() if ba.get(j)==i}
    for pg in {v['page'] for r in cr.values() for v in r.values()}:
        def centers(rows,excluded):
            return {i:median(xy(v)[1] for k,v in r.items() if k in ANCHORS and v['page']==pg) for i,r in rows.items() if i not in excluded and any(k in ANCHORS and v['page']==pg for k,v in r.items())}
        aa=centers(cr,matched);bb=centers(rr,set(matched.values()))
        all_y=sorted(set(centers(cr,{}).values()))
        if len(all_y)<2:continue
        pitch=median(y-x for x,y in zip(all_y,all_y[1:]))
        def near(src,dst):
            res={}
            for i,x in src.items():
                pairs=sorted((abs(x-y),j) for j,y in dst.items())
                if pairs and pairs[0][0]<pitch/2 and (len(pairs)==1 or pairs[1][0]>pairs[0][0]):res[i]=pairs[0][1]
            return res
        f,g=near(aa,bb),near(bb,aa)
        matched.update({i:j for i,j in f.items() if g.get(j)==i})
    return matched
def choose_ads(d,current,amount,source):
    cr,rr=table(current),table(amount);links=aligned(cr,rr);ret={};original={}
    for n,row in cr.items():
        current_v=row.get(DESC,{})
        v=rr.get(links.get(n),{}).get(DESC,{}) or current_v
        if v and current_v and not any(k in row for k in ANCHORS):v=current_v
        original[n]=v
    occupied=defaultdict(set)
    for n,v in original.items():
        for token in tokens(v):occupied[token].add(n)
    conflict={n for owners in occupied.values() if len(owners)>1 for n in owners}
    # Reverting one row can touch another original proposal: close the conflict component.
    while True:
        by=defaultdict(set)
        for n,v in original.items():
            for token in tokens(cr[n].get(DESC,{}) if n in conflict else v):by[token].add(n)
        more={n for owners in by.values() if len(owners)>1 for n in owners}-conflict
        if not more:break
        conflict.update(more)
    for n in conflict:original[n]=cr[n].get(DESC,{})
    indexed=defaultdict(list)
    for c in source:
        if c['k']==DESC:indexed[c['v']['page']].append(c['v'])
    for n,row in cr.items():
        old=original[n];cur=row.get(DESC,{})
        refs=[v for k,v in row.items() if k in ANCHORS];anchor=refs or list(row.values())
        pg=anchor[0]['page'];anchor=[v for v in anchor if v['page']==pg];cy=median(xy(v)[1] for v in anchor)
        w=d['pages'][pg];ref_ids=set().union(*(tokens(v) for v in refs))
        near=[v for v in indexed[pg] if abs(xy(v)[1]-cy)<=14]
        if not refs:near=[]
        options={}
        def add(v,kind,trim=0):
            t=sig(v)
            if t in options:return
            ids=v.get('words',[]);txt=v.get('text','');overlap=sum((pg,j) in ref_ids for j in ids)
            dy=abs(xy(v)[1]-cy) if ids else 0
            f=[bool(ids),len(ids)/10,dy/20,overlap/max(1,len(ids)),bool(FOOT.search(txt)),len(refs)/4,v.get('conf',0),trim/10,kind=='keep',kind=='current',kind=='new',kind=='trim',v.get('box',[0,0,0,0])[2]/1000 if ids else 0,len(txt)/80]
            options[t]=(v,kind,np.array(f,float))
        add(old,'keep');add(cur,'current');add({},'empty')
        for v in sorted(near,key=lambda x:(abs(xy(x)[1]-cy),sig(x)))[:12]:add(v,'new')
        for v in [old,cur]+near:
            if not v or v['page']!=pg:continue
            ids=v['words'];edges={0,len(ids)}
            for j,k in enumerate(ids):
                word,box=w[k][:2]
                if (pg,k) in ref_ids or MONEY.search(word) or word in ('|',';'):edges.update((j,j+1))
                if j and (box[0]-w[ids[j-1]][1][2]>12 or abs(box[1]-w[ids[j-1]][1][1])>8):edges.add(j)
            for lo in sorted(edges):
                for hi in sorted(edges):
                    if lo>=hi or (lo==0 and hi==len(ids)):continue
                    group=ids[lo:hi]
                    if not any(re.search('[a-z]',w[t][0],re.I) for t in group):continue
                    add(wordval(d,pg,group,v.get('conf',.5)),'trim',len(ids)-len(group))
        fixed=[u for u in options.values() if u[1] in ('keep','empty','current')]
        extra=sorted([u for u in options.values() if u[1] not in ('keep','empty','current')],key=lambda u:(u[2][3],u[2][2],u[2][7],sig(u[0])))[:24]
        delete_ok=bool(old and (FOOT.search(old['text']) or tokens(old)<=ref_ids or any(tokens(old)&tokens(v) for m,v in original.items() if m!=n)))
        ret[n]=(old,fixed+extra,delete_ok,bool(refs))
    return ret
def overlay(current,choices):
    out=current.copy()
    for n,v in choices.items():
        sid=f'{n}:{DESC}'
        if v:out[sid]=v
        else:out.pop(sid,None)
    return out
def apply_ads(current,rows,mode,model=None,penalty=1,margin=0,expanded=True,allow_delete=True,allow_both=True,allow_lines=True):
    base={n:a[0] for n,a in rows.items()}
    if mode=='protect':return overlay(current,base)
    priority=[]
    for n,(old,opts,delok,has_anchor) in rows.items():
        oldf=opts[0][2];eligible=[]
        for v,kind,f in opts:
            if sig(v)==sig(old) or (not expanded and kind in ('new','trim')) or (not v and allow_delete and not delok) or (v and not old and not has_anchor):continue
            if v and old and kind=='trim' and not allow_both and v['words'][0]!=old['words'][0] and v['words'][-1]!=old['words'][-1]:continue
            if v and not allow_lines and v['box'][3]-v['box'][1]>22:continue
            if mode=='rule':
                if v and old:score=2 if f[3]<oldf[3] and not f[4] else -1
                elif v:score=.5 if f[2]<.35 and f[3]==0 and not f[4] else -1
                else:score=1 if delok else -1
            else:
                x=np.r_[f,oldf];e,recover,harm=x@model[0]+model[1]
                score=e+max(0,recover)-penalty*max(0,harm)
            if score>margin:eligible.append((score,v))
        if eligible:
            score,v=max(eligible,key=lambda u:u[0]);priority.append((score,n,v))
    occupied=defaultdict(set)
    for n,v in base.items():
        for t in tokens(v):occupied[t].add(n)
    for _,n,v in sorted(priority,key=lambda u:(-u[0],u[1])):
        if any(occupied[t]-{n} for t in tokens(v)):continue
        for t in tokens(base[n]):occupied[t].discard(n)
        base[n]=v
        for t in tokens(v):occupied[t].add(n)
    return overlay(current,base)
