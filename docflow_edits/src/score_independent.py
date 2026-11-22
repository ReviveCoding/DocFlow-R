"""Score a sealed registration packet after independent double annotation and adjudication."""
from freeze import *
import argparse
def index(rows,field):
    out={r[field]:r for r in rows}
    if len(out)!=len(rows):raise ValueError('Duplicate packet entries')
    return out
def answer(role,doc):
    x=doc['fields'][role];kind=x['status']
    if kind not in ('value','explicit_absence','verified_blank','unreadable'):raise ValueError('Unresolved answer')
    if kind=='value' and (not x.get('text','').strip() or x.get('page') is None or not x.get('box')):raise ValueError('Positive label requires evidence')
    if kind=='value' and x.get('page',-1)<0:raise ValueError('Bad page')
    return x
def main():
    ap=argparse.ArgumentParser()
    for arg in ('receipt','queue','predictions','reader_a','reader_b','adjudication','output'):ap.add_argument(arg,type=Path)
    a=ap.parse_args();receipt=jread(a.receipt)
    assert shafile(a.queue)==receipt['queue_sha'] and shafile(a.predictions)==receipt['predictions_sha']
    q=index(jread(a.queue),'id');pr=index(jread(a.predictions),'id')
    raw=[jread(v) for v in (a.reader_a,a.reader_b,a.adjudication)]
    assert len({r['annotator'] for r in raw})==3 and all(r['annotator'].strip() for r in raw)
    assert all(r['queue_sha']==receipt['queue_sha'] for r in raw)
    assert all(r['blinded_to_predictions'] is True for r in raw[:2]) and all(r['independent_first_pass'] is True for r in raw[:2])
    readers=[index(r['documents'],'id') for r in raw];assert set(q)==set(pr)==set(readers[0])==set(readers[1])
    out=[];resolved=0
    for i,row in q.items():
        res=dict(id=i,group=row['group'],fields={})
        for k in N.ROLES:
            left=answer(k,readers[0][i]);right=answer(k,readers[1][i])
            if left!=right:
                if i not in readers[2]:raise ValueError('A third reader must resolve disagreement '+i)
                final=answer(k,readers[2][i]);resolved+=1
            else:final=left
            if final['status']=='unreadable':res['fields'][k]={'excluded':'human_unreadable'};continue
            g=[final] if final['status']=='value' else [];res['fields'][k]={'positive':bool(g)}
            for label,col in [('current','old'),('probe','probe')]:
                v=pr[i][col][k];act=pr[i]['states'].get('-1:'+k) if col=='probe' else None
                res['fields'][k][label]=verdict(k,act or dict(state='value' if v.get('text') else 'legacy_empty',value=v),g)
        out.append(res)
    from diagnose import interval
    summary={}
    for k in N.ROLES:
        rows=[r for r in out if 'excluded' not in r['fields'][k]]
        if not rows:continue
        nposit=sum(r['fields'][k]['positive'] for r in rows);neg=len(rows)-nposit
        def vals(r):
            x=r['fields'][k];return x['probe']['n']+x['current']['n'] if k==N.ROLES[0] else [x['probe']['absent_fp']-x['current']['absent_fp'],int(not x['positive'])]
        def sta(x):return 2*x[0]/(2*x[0]+x[1]+x[2])-2*x[3]/(2*x[3]+x[4]+x[5]) if k==N.ROLES[0] else x[0]/x[1]
        effect=interval(rows,vals,sta) if (nposit if k==N.ROLES[0] else neg) else None
        summary[k]=dict(evaluable=len(rows),unreadable=len(out)-len(rows),positive=nposit,absent=neg,estimate=effect)
    a.output.mkdir(parents=True,exist_ok=False)
    stream(a.output/'paired.jsonl.gz',out);save(a.output/'receipt.json',dict(inputs={p.name:shafile(p) for p in (a.queue,a.predictions,a.reader_a,a.reader_b,a.adjudication)},adjudicated=resolved,summary=summary))
if __name__=='__main__':main()
