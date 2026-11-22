"""OCR-only Amendment reader. Raw form metadata and labels are never inputs."""
import re,math,statistics
from serving_policy import candidates,make_value,template,clean
from fields import center,val
ROLES=('registrant_name','foreign_principle_name')
EMPTY=re.compile(r'^(?:n\s*[./-]?\s*a|none|not applicable|no foreign principals?)[. ]*$',re.I)
REFERENCE=re.compile(r'\b(?:see|refer to|attached|attachment|exhibit|appendix)\b',re.I)
QUESTION=re.compile(r'^\d{1,2}[.)]$')
def route(d):
    words=d['pages'][0] if d['pages'] else []
    title=' '.join(clean(w[0]) for w in words if center(w[1])[1]<120)
    types=[k for k,rx in [('amendment',r'\bamendment\s+(?:to|of|exhibit|registration)'),('short',r'\bshort\s*form\s+registration'),('dissemination',r'\bdissemination\s+report')] if re.search(rx,title)]
    return types[0] if len(types)==1 else 'other'
def options(d,k,adaptive,trim):
    typ,prior=candidates(d);w=d['pages'][0] if d['pages'] else []
    c={};heads=[];xy=[center(t[1]) for t in w];tokens=[clean(t[0]) for t in w]
    def put(ids,style,amount=0.,cut=0):
        v=make_value(w,ids)
        if not v:return
        txt=v['text'];ss=txt.lower();entries=txt.split()
        f=[float(style=='window'),float(style=='inline'),float(style=='legacy'),min(len(entries),25)/10,
           min(len(txt),140)/60,min(8,amount),float(cut),sum(ch.isdigit() for ch in txt)/len(txt),
           float(bool(re.search(r'\b(?:inc|llc|corp|group|associates|association|of|llp|pllc|ltd)\b',ss))),
           float(bool(re.search(r'\b(?:amendment|registration no|address|purpose|exhibit|statement|hereby|attached|registrant)\b',ss))),
           sum(bool(QUESTION.match(z)) for z in entries),float(bool(re.search(r'\b\d{4,}\b',ss)))]
        b=2+1.5*f[0]+.35*f[1]+.2*f[8]-2*f[9]-2*f[10]-1.8*f[11]-.07*f[5]-.08*f[6]-.4*max(0.,f[3]-1.4)
        key=tuple(v['words'])
        if key not in c or b>c[key]['rule']:c[key]=dict(value=v,features=f,rule=b,origin=style)
    for v in prior.get(k,{}).values():put(v['words'],'legacy')
    for j,s in enumerate(tokens):
        if not ((k==ROLES[0] and s.startswith('registrant')) or (k==ROLES[1] and s.startswith('princip'))):continue
        before=tokens[max(0,j-6):j]
        if 'name' not in before or (k==ROLES[1] and 'foreign' not in before):continue
        x,y=xy[j]
        if not 135<y<920:continue
        heads.append(j)
        if not adaptive:continue
        h=max(6,w[j][1][3]-w[j][1][1]);left=w[j-before[::-1].index('name')-1][1][0]-30
        right=min([w[a][1][0]-4 for a,(xx,yy) in enumerate(xy) if xx>x+40 and abs(yy-y)<1.35*h and (QUESTION.match(w[a][0]) or tokens[a] in ('registration','address'))]+[966])
        bottom=min([yy-.5*h for a,(xx,yy) in enumerate(xy) if y+1.15*h<yy and left-20<xx<right and QUESTION.match(w[a][0])]+[min(950,y+8*h)])
        lines=[]
        for a in sorted([a for a,(xx,yy) in enumerate(xy) if left-14<=xx<right and y-0.65*h<yy<bottom and (yy>y+.65*h or w[a][1][0]>w[j][1][2]+3)],key=lambda a:(xy[a][1],xy[a][0])):
            if not lines or abs(xy[a][1]-statistics.median(xy[t][1] for t in lines[-1]))>.64*h:lines.append([])
            lines[-1].append(a)
        lines=[sorted(line,key=lambda a:xy[a][0]) for line in lines]
        def add(ids):
            if not ids:return
            dist=max(0,(xy[ids[0]][1]-y)/h);style='inline' if dist<.7 else 'window'
            put(ids,style,dist)
            if trim:
                for pos in range(1,len(ids)):
                    a=ids[pos];last=ids[pos-1]
                    if w[a][1][0]-w[last][1][2]>2*h or tokens[a] in ('registration','address','number','amendment') or QUESTION.match(w[a][0]) or re.fullmatch(r'\d{4,}',tokens[a]):put(ids[:pos],style,dist,1)
                if tokens[ids[0]] in ('agent','or','name','registrant') or not tokens[ids[0]]:put(ids[1:],style,dist,1)
        for line in lines[:3]:add(line)
        if len(lines)>1 and xy[lines[1][0]][1]-xy[lines[0][0]][1]<1.8*h:add(lines[0]+lines[1])
    return list(c.values()),heads
def decide(opts,heads,base,guard,model=None,cut=.5,gap=0):
    invalid=lambda s:bool(EMPTY.fullmatch(s) or REFERENCE.search(s))
    def rate(o):
        if not model:return o['rule']
        z=model['b']+sum(a*b for a,b in zip(o['features'],model['w']))
        return 1/(1+math.exp(-max(-40,min(40,z))))
    ranked=sorted((o for o in opts if not invalid(o['value']['text']) and o['features'][9]==0 and not o['features'][10] and o['features'][7]<.55),key=lambda o:(-rate(o),o['value']['words']))
    ranked=list({o['value']['text'].strip().casefold():o for o in reversed(ranked)}.values())[::-1] if ranked else []
    ranked.sort(key=lambda o:-rate(o))
    empty=next((o for o in opts if EMPTY.fullmatch(o['value']['text'])),None)
    if ranked and heads and rate(ranked[0])>=(cut if model else 1.4) and (len(ranked)<2 or rate(ranked[0])-rate(ranked[1])>=gap):
        o=ranked[0];return dict(state='value',reason=o['origin'],value=o['value'],anchor=heads[0])
    if not guard:return dict(state='value' if base.get('text') else 'legacy_empty',reason='fallback',value=base)
    if heads and empty and not ranked and not any(REFERENCE.search(o['value']['text']) for o in opts):
        return dict(state='confirmed_absent',reason='explicit_marker',value=val(),evidence=empty['value'],anchor=heads[0])
    return dict(state='review',reason='no_role_header' if not heads else 'insufficient_or_ambiguous',value=val())
