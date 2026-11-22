"""Development-only sensitivity and attribution, preserving the original selection."""
from diagnose import *
from reg_study import actual
from registration import confusion
from fields import heuristic,slots
def group_fresh(hist):
    c=jread(OLD/'evidence/cohorts.json')
    from reg_study import S
    pairs=[];uf={}
    def root(k):
        uf.setdefault(k,k)
        while uf[k]!=k:uf[k]=uf[uf[k]];k=uf[k]
        return k
    for i in c['fresh'][AD]:
        d=jread(OLD/'work/store/ocr'/(i+'.json'));fp=S.landmarks(d);route,sim,_=S.choose(fp,S.PARAM['landmarks'])
        gid='ocr:'+str(c['group'][i]);uf[root(gid)]=root('layout:'+route);pairs.append((i,gid,route,sim,len(fp)))
    groups={i:root(gid) for i,gid,*_ in pairs};rs=[dict(r,group=groups[r['id']]) for r in hist if r['cohort']=='fresh']
    return dict(routes=[dict(id=i,route=route,sim=sim,landmarks=n) for i,_,route,sim,n in pairs],all=ad_metrics(rs,'probe'),low_overlap=ad_metrics([r for r in rs if r['id'] in c['ad_low_overlap']],'probe'),note='pool unresolved fingerprint routes into one conservative sensitivity cluster')
def supplement():
    from reg_study import S
    reg=readrows(R/'reg_development.jsonl.gz');ads=readrows(R/'ad_development.jsonl.gz')
    summary=[];a2=[]
    for h in FOLDS:
        mask=mid(set(FOLDS)-{h})
        for i,base,amt,rows,_,_,_ in recs(mask,h):
            # All candidate families already produced by the frozen C11 generator are eligible.
            d=doc(i);raw,cs=raw_cs(mask,i);option_set={P.sig(c['v']) for c in cs if c['k']==D}
            restricted={n:(old,[t for t in opts if t[1] in ('keep','empty','current') or P.sig(t[0]) in option_set],dv,has) for n,(old,opts,dv,has) in rows.items()}
            new=P.apply_ads(base,restricted,'rule',expanded=True)
            sc=Score(gold(i),base);a2.append(dict(id=i,group=ROWINFO[i]['component'],gold_rows=len(sc.gold),scores={'C11':sc.metrics(base),'all_existing_rule':sc.metrics(new)}))
    for i in REG_FIT:
        if REGISTRY[i]['template']!='Amendment':continue
        d=doc(i);b=bundle(i);raw=actual(i);true=gold(i)['single'];w=d['pages'][0];typ,old=S.candidates(d);route=b[0]
        fixed=S.guarded(raw,route,old,S.PARAM['adapt'],S.PARAM['gate']) if route=='amendment' else b[1]
        for k in N.ROLES:
            opts,heads=b[2].get((k,0,0),([],[]));more=[]
            for o in opts:
                ix=o['value']['words']
                for j in range(1,len(ix)):
                    a=ix[j];prev=ix[j-1];height=max(3,w[a][1][3]-w[a][1][1])
                    if w[a][1][0]-w[prev][1][2]>2*height or N.clean(w[a][0]) in ('registration','address','number','amendment') or N.QUESTION.match(w[a][0]):
                        v=N.make_value(w,ix[:j])
                        if v:
                            # Recompute features on the same original fixed window with its trimmed end.
                            f=o['features'].copy();f[3]=min(25,len(v['words']))/10;f[4]=min(140,len(v['text']))/60
                            f[6]=1;f[7]=sum(ch.isdigit() for ch in v['text'])/len(v['text']);f[9]=int(bool(re.search(r'\b(?:amendment|registration no|address|exhibit|statement|registrant)\b',v['text'],re.I)));f[10]=sum(bool(N.QUESTION.match(z)) for z in v['text'].split());f[11]=int(bool(re.search(r'\b\d{4,}\b',v['text'])))
                            more.append(dict(value=v,features=f,rule=2+.2*f[8]-2*f[9]-2*f[10]-1.8*f[11]-.08,origin='fixed_trim'))
            curr=b[1].get('-1:'+k,val());g=true.get(k,[]);row=dict(id=i,group=ROWINFO[i]['component'],field=k,route_only=confusion(k,fixed.get('-1:'+k,val()),g),fixed_candidates=len(opts),extra_candidates=len(more))
            for guard in (0,1):
                act=N.decide(opts+more,heads,curr,guard) if route=='amendment' else dict(state='value',value=curr)
                row[f'fixed_trim_guard{guard}']=verdict(k,act,g)
            summary.append(row)
    hist=readrows(R/'historical_scores.jsonl.gz')
    stream(R/'factorial_supplement.jsonl.gz',summary+a2);save(R/'sensitivity.json',dict(ad_original_candidates=ad_metrics(a2,'all_existing_rule'),fresh_grouping=group_fresh(hist)))
if __name__=='__main__':supplement()
