from study import *
from freeze import readrows,ad_metrics,interval
from reg_study import N,verdict,call,bundle,fit
from scipy.stats import binom
def overlap(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return x/max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-x)
def reach(rows,g):
    truth=[r[D] for r in g if D in r];out={}
    for expanded in (False,True):
        mat=np.zeros((len(truth),len(rows)),np.int32);loc=mat.copy()
        for j,(old,choices,_,_) in enumerate(rows.values()):
            cs=[v for v,k,_ in choices if v and (expanded or k not in ('new','trim'))]
            for a,rr in enumerate(truth):
                for v in cs:
                    if match(D,v['text'],[rr],AD):
                        mat[a,j]=1
                        if v['page']==rr['page'] and overlap([s/1000 for s in v['box']],rr['box'])>=.30:loc[a,j]=1
        pairs=lambda m:int(m[linear_sum_assignment(-m)].sum())
        out['expanded' if expanded else 'original']=[pairs(mat),pairs(loc),len(truth)]
    return out
def tie_range(sc,rows):
    ordered=[v for _,v in sorted(rows.items()) if v];n=max(len(ordered),len(sc.gold))
    if not n:return [0,0]
    cols=[sc.col(v) for v in ordered]+[sc.col({})]*(n-len(ordered));ng=len(sc.gold)
    mat=np.column_stack(cols);mat=np.vstack([mat[:ng],np.repeat(mat[ng:ng+1],n-ng,axis=0)])
    ok=(mat==0)&(np.arange(n)[:,None]<ng)&(np.arange(n)[None,:]<len(ordered))
    return [int(ok[linear_sum_assignment(mat*(n+1)+sign*ok)].sum()) for sign in (1,-1)]
def ad():
    results=[]
    for h in FOLDS:
        for i,base,amount,rows,_,_,_ in recs(mid(set(FOLDS)-{h}),h):
            sc=Score(gold(i),base);chosen=P.apply_ads(base,rows,'rule',expanded=False)
            exact0=set(sc.metrics(base)[2]);exact1=set(sc.metrics(chosen)[2])
            opts=lambda mode:P.apply_ads(base,rows,mode)
            rr=[]
            for n,(v,choices,guard,anchor) in rows.items():
                c=base.get(f'{n}:{D}',{});sel=chosen.get(f'{n}:{D}',{})
                rr.append(dict(row=n,baseline=c.get('words',[]),protected=v.get('words',[]),selected=sel.get('words',[]),page=sel.get('page'),options=len(choices),deletion_guard=guard,anchor=anchor,reason='unchanged' if c==sel else ('restore' if not c.get('text') and sel.get('text') else ('trim_or_replace' if sel else 'delete'))))
            results.append(dict(id=i,group=ROWINFO[i]['component'],pages=len(doc(i)['pages']),gained=sorted(exact1-exact0),lost=sorted(exact0-exact1),correct=[len(exact0),len(exact1)],rows=rr,reach=reach(rows,sc.gold),tie_range_old=tie_range(sc,table(base)),tie_range_new=tie_range(sc,table(chosen))))
    stream(R/'ad_row_diagnostics.jsonl.gz',results)
def analysis():
    ad=readrows(R/'ad_development.jsonl.gz');reg=readrows(R/'reg_development.jsonl.gz');hist=readrows(R/'historical_scores.jsonl.gz')
    def adtab(rs,a):return {'docs':len(rs),'groups':len(set(x['group'] for x in rs)),'rows':sum(x['gold_rows'] for x in rs),'avg_loss':float(np.mean([x['scores'][a][0] for x in rs])),'perfect':sum(x['scores'][a][1] for x in rs),'effect':ad_metrics(rs,a)}
    dev={arm:adtab(ad,arm) for arm in ad[0]['scores']};raw=[r for r in hist if r['corpus']==AD]
    c= jread(OLD/'evidence/cohorts.json')
    def histtab(rs):
        joined=[]
        for i in sorted({v['id'] for v in rs}):
            rows=[v for v in rs if v['id']==i];x=dict(rows[0]);x['scores']={a:np.mean([v['scores'][a] for v in rows],axis=0).tolist() for a in ('C11','probe')};joined.append(x)
        return {a:adtab(joined,a) for a in ('C11','probe')}
    strata={key:histtab([r for r in raw if r['cohort']==key]) for key in ('dev','refresh','final','fresh')}
    for cohort in sorted({tag for r in raw if r['cohort']=='final' for tag in r['cohorts']}):
        strata['final/'+cohort]=histtab([r for r in raw if r['cohort']=='final' and cohort in r['cohorts']])
    strata['fresh/low_overlap']=histtab([r for r in raw if r['id'] in c['ad_low_overlap']])
    def regtab(rs,arms):
        s={}
        for k in N.ROLES:
            out={};pop=[r['fields'][k] for r in rs]
            for a in arms:
                vals=[r[a] for r in pop if a in r];n=np.sum([v['n'] for v in vals],axis=0);p=sum(r['positive'] for r in pop)
                out[a]=dict(tp=int(n[0]),fp=int(n[1]),fn=int(n[2]),f1=2*int(n[0])/max(1,2*int(n[0])+int(n[1])+int(n[2])),positive=p,absent=len(rs)-p,absent_fp=sum(v['absent_fp'] for v in vals),reviews=sum(v['review'] for v in vals),states=dict(Counter(v['state'] for v in vals)))
            s[k]=out
        return s
    regdev=[r for r in reg if r['form']=='Amendment'];rh=[r for r in hist if r['corpus']==REG]
    def name_ci(rs,arm):
        def v(r):
            x=r['fields'][N.ROLES[0]];return x[arm]['n']+x['current']['n']
        f=lambda x:2*x[0]/(2*x[0]+x[1]+x[2])-2*x[3]/(2*x[3]+x[4]+x[5])
        def e(r):
            x=r['fields'][N.ROLES[1]];return [x[arm]['absent_fp']-x['current']['absent_fp'],int(not x['positive'])]
        return dict(f1=interval(rs,v,f),false_on_absent=interval(rs,e,lambda x:x[0]/x[1]))
    rr=readrows(R/'ad_row_diagnostics.jsonl.gz');g=defaultdict(list)
    for i in ad:g[i['group']].append(i)
    best=max(g,key=lambda k:sum(r['scores']['selected'][1]-r['scores']['C11'][1] for r in g[k]))
    rec={x:np.sum([r['reach'][x] for r in rr],0).tolist() for x in ('original','expanded')}
    out=dict(ad_dev=dev,ad_archived=strata,reg_dev=regtab(regdev,[k for k in regdev[0]['fields'][N.ROLES[0]] if k not in ('positive','reachable')]),reg_development_ci={k:name_ci(regdev,k) for k in ('rule111','selected')},
         reg_archived={form:regtab([r for r in rh if r['cohort']==form],['current','probe']) for form in sorted({r['cohort'] for r in rh})},reg_historical_ci=name_ci([r for r in rh if r['cohort']=='Amendment'],'probe'),
         reg_route=dict(Counter(r['form']+'/'+r['route'] for r in reg)),reg_reach={k:sum(r['fields'][k]['reachable'] for r in regdev) for k in N.ROLES},
         archive=dict(records=len(hist),source_checks=sum(r['source_checks'] for r in hist),bad=sum(r['source_errors'] for r in hist),changes=dict(Counter(r['cohort'] for r in hist if r['changed'])),cached_reg_mismatches=sum(not x['cached_equal'] for r in rh for x in r['fields'].values())),
         candidate_reach=rec,rows=dict(gain=sum(len(r['gained']) for r in rr),lost=sum(len(r['lost']) for r in rr),tied_docs=sum(r['tie_range_old'][1]!=r['tie_range_old'][0] or r['tie_range_new'][1]!=r['tie_range_new'][0] for r in rr),top_group=best,drop_top=ad_metrics([r for r in ad if r['group']!=best],'selected'),group_equal_gain=float(np.mean([sum(r['scores']['selected'][1]-r['scores']['C11'][1] for r in rs)/max(1,sum(r['gold_rows'] for r in rs)) for rs in g.values()]))))
    save(R/'analysis.json',out)
if __name__=='__main__':ad();analysis()
