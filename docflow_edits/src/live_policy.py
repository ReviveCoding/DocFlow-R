import time
import numpy as np
import serving_policy as S
import ad_editor as A
import names as N
def apply(d,raw,reviewed=(),ad='old_rule',names=None,probe=False):
    start=time.perf_counter();reviewed=set(reviewed);meta={}
    if d['corpus']==S.AD and ad!='C11':
        cs=S.proposals(d,raw)
        if cs:
            par=S.PARAM;z=(np.asarray([v['f'] for v in cs])-par['mean'])/par['scale']
            probs=1/(1+np.exp(-np.clip(z@np.asarray(par['coef'])+par['intercept'],-700,700)))
        else:probs=[]
        route=S.choose(S.landmarks(d),S.PARAM['landmarks'])[0]
        def reorder(v):return S.regroup(v,route,S.PARAM['row_offsets'],'layout_offsets')
        control=reorder(S.dispatch(raw,cs,probs,S.PARAM['T'],'C11'))
        amount=reorder(S.dispatch(raw,cs,probs,S.PARAM['T'],'amount',(S.KEYS[0],)))
        rows=A.choose_ads(d,control,amount,cs);out=A.apply_ads(control,rows,'rule',expanded=ad=='expanded_rule')
        for key in set(control)|set(out):
            if control.get(key)!=out.get(key):
                if key.split(':')[1]!=A.DESC:raise ValueError(key)
                v=out.get(key) or {};meta[key]=dict(state='value' if v else 'deleted',reason='row_evidence',value=v)
    else:
        control=S.augment(d,raw,True);out=control.copy()
        if d['corpus']==S.REG and (probe or any(v!='current' for v in (names or {}).values())) and N.route(d)=='amendment':
            for k in N.ROLES:
                if not probe and (names or {}).get(k,'current')=='current':continue
                key='-1:'+k;v=N.decide(*N.options(d,k,1,1),out.get(key,S.val()),1)
                meta[key]=v;out[key]=v['value']
    # Reproduce the existing service's protection for both paths.
    for sid in reviewed:
        if out.get(sid)==raw.get(sid):continue
        n,k=sid.split(':',1)
        if n=='-1':out[sid]=raw[sid];meta.pop(sid,None);continue
        for s in list(out):
            if not s.startswith('-1:') and s.split(':',1)[1]==k:del out[s];meta.pop(s,None)
        out.update({s:v for s,v in raw.items() if not s.startswith('-1:') and s.split(':',1)[1]==k})
    return out,meta,time.perf_counter()-start
