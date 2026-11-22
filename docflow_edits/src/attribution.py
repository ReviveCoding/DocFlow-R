"""Read-only instrumentation of the frozen candidate factory and error attribution."""
from diagnose import *
import inspect,hashlib
from reg_study import N,actual
from difflib import SequenceMatcher
def scope():
    s=inspect.getsource(P.choose_ads)
    assert s.count('options={}')==1 and s.count('if t in options:return')==1 and s.count('[:24]')==1
    s=s.replace('options={}','options={};attempts=[]').replace('if t in options:return','attempts.append(t)\n            if t in options:return').replace('[:24]','').replace('ret[n]=(old,fixed+extra,delete_ok,bool(refs))','ret[n]=(old,fixed+extra,delete_ok,bool(refs),len(attempts))')
    ns=P.__dict__.copy();exec(compile(s,'frozen_candidate_trace','exec'),ns);return ns['choose_ads']
def run():
    expanded=scope();out=[];aggregate=Counter();slices=defaultdict(list);dev=readrows(R/'ad_development.jsonl.gz');byid={r['id']:r for r in dev}
    for f in FOLDS:
        mask=mid(set(FOLDS)-{f})
        for i,base,amt,rows,_,_,_ in recs(mask,f):
            raw,cs=raw_cs(mask,i);pre=expanded(doc(i),base,amt,cs);trimmed={n:v[:4] for n,v in pre.items()};g=gold(i)['rows']
            pre_rec=reach(trimmed,g);post_rec=reach(rows,g)
            traces=[]
            for n,(_,opts,_,_,tries) in pre.items():
                surviving={P.sig(v) for v,k,_ in rows[n][1]}
                drop=[dict(kind=k,page=v.get('page'),words=v.get('words',[])) for v,k,_ in opts if P.sig(v) not in surviving]
                z=dict(row=n,attempts=tries,unique=len(opts),after=len(surviving),duplicates=tries-len(opts),dropped=drop)
                traces.append(z);aggregate.update({k:z[k] for k in ('attempts','unique','after','duplicates')});aggregate['dropped']+=len(drop)
            d=doc(i);tb=P.table(base)
            subs={'multi_page':len(d['pages'])>1,'one_page':len(d['pages'])==1,'sparse_row':any(len(r)<=2 for r in tb.values()),'multi_line_candidate':any(v and v['box'][3]-v['box'][1]>22 for _,oo,_,_ in rows.values() for v,_,_ in oo)}
            for key,yes in subs.items():
                if yes:slices[key].append(byid[i])
            out.append(dict(id=i,before=pre_rec,after=post_rec,rows=traces))
    reg=[]
    for r in readrows(R/'reg_development.jsonl.gz'):
        if r['form']!='Amendment':continue
        i=r['id'];b=bundle(i);gs=gold(i)['single']
        for k in N.ROLES:
            g=gs.get(k,[]);v=call(k,b,'rule111',None);fact=r['fields'][k];err='correct'
            norm=lambda t:''.join(ch for ch in t.lower() if ch.isalnum())
            txt=norm(v['value']['text']);other=gs.get(next(t for t in N.ROLES if t!=k),[])
            if not fact['rule111']['n'][0]:
                if not g:err='absent_false_value' if txt else v['state']
                elif not txt:err='review_or_empty'
                elif other and match(k,v['value']['text'],other,REG):err='other_role'
                elif any(norm(x['text']) in txt for x in g):err='long_span'
                elif any(txt in norm(x['text']) for x in g):err='short_span'
                else:err='other_mismatch'
            reg.append(dict(id=i,role=k,route=r['route'],candidate_reachable=fact['reachable'],tp=fact['rule111']['n'][0],error=err))
    stream(R/'candidate_cap_audit.jsonl.gz',out);stream(R/'reg_error_attribution.jsonl.gz',reg)
    save(R/'extra_audits.json',dict(candidate_cap=aggregate,oracle={stage:np.sum([r[stage]['expanded'] for r in out],axis=0).tolist() for stage in ('before','after')},slices={k:{'documents':len(v),'estimates':ad_metrics(v,'selected')} for k,v in slices.items()},names={k:dict(Counter(r['error'] for r in reg if r['role']==k)) for k in N.ROLES},rank_reachable={k:sum(r['tp'] and r['candidate_reachable'] for r in reg if r['role']==k) for k in N.ROLES}))
if __name__=='__main__':run()
