from pathlib import Path
import sys
HERE=Path(__file__).resolve().parents[1];PRE=HERE.parent/'docflow_followup_exec'
sys.path.insert(0,str(PRE/'src'))
from base import *
sys.path.insert(0,str(PRE/'deployment'))
import serving_policy as S
import names as N
from registration import pick_tag,value,confusion
from sklearn.linear_model import LogisticRegression
from functools import lru_cache
R=HERE/'results'
def actual(i):
    m=REGISTRY.get(i,{})
    if m.get('role')=='fit':
        keys=[f'results/predictions/{REG}-17-oof{j}/{i}.json' for j in range(3)]
        return packed(next(n for n in keys if n in ARCHIVE.NameToInfo))
    return basic(i)
@lru_cache(160)
def bundle(i):
    d=doc(i);raw=actual(i);return input_bundle(d,raw)
def input_bundle(d,raw):
    route=N.route(d);control=S.augment(d,raw,True)
    return route,control,{(k,a,t):N.options(d,k,a,t) for k in N.ROLES for a in (0,1) for t in (0,1)} if route=='amendment' else {}
def fit(ids):
    x=[];y=[];w=[]
    for i in ids:
        route,_,choices=bundle(i)
        if route!='amendment':continue
        cs=choices[N.ROLES[0],1,1][0];g=gold(i)['single'].get(N.ROLES[0],[])
        for c in cs:
            x.append(c['features']);y.append(bool(g) and match(N.ROLES[0],c['value']['text'],g,REG));w.append(1/max(1,len(cs)))
    if len(set(y))<2:return None
    m=LogisticRegression(C=1,max_iter=350,random_state=17).fit(x,y,sample_weight=np.asarray(w)*len(w)/sum(w))
    return {'w':m.coef_[0].tolist(),'b':float(m.intercept_[0])}
def arms():return ['current','nearest','route_only']+[f'rule{a}{t}{g}' for a in (0,1) for t in (0,1) for g in (0,1)]+[f'learn_{cut}_{gap}' for cut in (.5,.7) for gap in (0,.15)]+['empty','review']
def call(k,b,config,model):
    route,current,opts=b;orig=current.get('-1:'+k,val())
    old=dict(state='value' if orig['text'].strip() else 'legacy_empty',reason='current',value=orig)
    if config in ('current','route_only') or route!='amendment':return old
    if config in ('empty','review'):return dict(state=config,reason='diagnostic',value=val())
    if config=='nearest':
        cs,heads=opts[k,1,0];w=[o for o in cs if o['origin'] in ('inline','window')]
        if not w:return dict(state='review',reason='missing',value=val())
        o=min(w,key=lambda c:(c['features'][5],c['value']['words'][0]));return dict(state='value',reason='nearest',value=o['value'])
    trained=config.startswith('learn')
    a,t,g=(1,1,1) if trained else map(int,config[4:])
    cut,gap=(map(float,config.split('_')[1:]) if trained else (.5,0))
    return N.decide(*opts[k,a,t],orig,g,model if trained and k==N.ROLES[0] else None,cut,gap if k==N.ROLES[0] else 0)
def verdict(k,act,g):
    v=act['value'];return dict(n=confusion(k,v,g),review=int(act['state']=='review'),state=act['state'],absent_fp=int(not g and bool(v['text'].strip())))
def scores(i,model,aux=False):
    b=bundle(i);gs=gold(i)['single'];r=dict(id=i,form=REGISTRY.get(i,{}).get('template','Short-Form'),group=ROWINFO[i]['component'],route=b[0],fields={})
    for k in N.ROLES:
        g=gs.get(k,[]);rec={arm:verdict(k,call(k,b,arm,model),g) for arm in arms()}
        if aux and i in REG_FIT:
            tr=[v for v in REG_FIT if fold(i)!=fold(v)];typ=S.template(doc(i)['pages'][0]);tag=pick_tag(tr,k,typ)
            rec['old_aux']=verdict(k,dict(state='value',value=value(i,k,tag,'N00',2.25)),g)
        options=b[2].get((k,1,1),([],[]))[0];rec['reachable']=any(confusion(k,v['value'],g)[0] for v in options)
        rec['positive']=bool(g);r['fields'][k]=rec
    return r
def pick(rs,k):
    rs=[r['fields'][k] for r in rs if r['form']=='Amendment']
    def f(a):
        t,p,n=np.sum([r[a]['n'] for r in rs],axis=0);return 2*t/max(1,2*t+p+n)
    if k==N.ROLES[1]:return 'current'
    s='rule111';t=max((a for a in arms() if a.startswith('learn')),key=f)
    best=t if f(t)-f(s)>=.02 else s
    if f(best)-f('current')<=.02 or sum(r[best]['review'] for r in rs)>len(rs)*.05:return 'current'
    return best
def main():
    folds={};outer=[];evidence=[]
    for h in FOLDS:
        tr=[i for i in REG_FIT if fold(i)!=h];inner=[]
        for j in set(FOLDS)-{h}:
            m=fit([i for i in tr if fold(i)!=j]);inner.extend(scores(i,m) for i in tr if fold(i)==j)
        choice={k:pick(inner,k) for k in N.ROLES};folds[h]=choice;m=fit(tr)
        for i in group_ids(REG_FIT,[h]):
            r=scores(i,m,True)
            for k in N.ROLES:
                r['fields'][k]['selected']=r['fields'][k][choice[k]]
                evidence.append(dict(id=i,field=k,arm=choice[k],selected=call(k,bundle(i),choice[k],m),probe=call(k,bundle(i),'rule111',m)))
            outer.append(r)
    model=fit(REG_FIT);final={k:pick(outer,k) for k in N.ROLES}
    for i in SHORT:
        r=scores(i,model)
        for k in N.ROLES:r['fields'][k]['selected']=r['fields'][k][final[k]]
        outer.append(r)
    save(R/'reg_decisions.json',dict(folds=folds,final=final,model=model,diagnostic='rule111'))
    stream(R/'reg_development.jsonl.gz',outer);stream(R/'reg_actions.jsonl.gz',evidence)
    print('REG COMPLETE',final)
if __name__=='__main__':main()
