from freeze import *
from live_policy import apply
from cpu_table_reader import cell_spans,form_rows
import zipfile
os.environ['DF_ARCHIVED_REPLAY']='1'
seal=jread(R/'freeze.json')
for path,digest in seal['sha256'].items():assert shafile(HERE.parent/path)==digest,path
coh=jread(OLD/'evidence/cohorts.json')
old=np.load(OLD/'evidence/cpu_table_weights.npz')
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def preds(shard):
    by={}
    for i,m in REGISTRY.items():
        if m['corpus']==AD and m['role'] in ('dev','refresh','final'):by[i]=(AD,m['role'],SEEDS)
    for i in coh['fresh'][AD]:by[i]=(AD,'fresh',(0,))
    for form,ids in coh['registration_holdout'].items():
        for i in ids:by[i]=(REG,form,(0,))
    for i,(corpus,cohort,seeds) in sorted(by.items()):
        if int(i[:6],16)%4!=shard:continue
        d=jread(OLD/'work/store/ocr'/(i+'.json'))
        for seed in seeds:
            raw=frozen_pred(corpus,i,seed) if seed else heuristic(d,slots(d))
            if corpus==AD and not seed:raw=form_rows(raw,cell_spans(d,old))
            control=S.augment(d,raw,True)
            probe,states,_=apply(d,raw,ad=seal['ad_probe'],probe=True)
            if corpus==AD:assert {k:v for k,v in control.items() if not k.endswith(':program_desc')}=={k:v for k,v in probe.items() if not k.endswith(':program_desc')}
            errors=checks=0
            for act in states.values():
                v=act.get('evidence') or act.get('value')
                if v and v.get('text'):
                    ii=v['words'];w=d['pages'][v['page']];checks+=1
                    if not ii or ' '.join(w[j][0] for j in ii)!=v['text'] or box_union([w[j][1] for j in ii])!=v['box']:errors+=1
            yield dict(id=i,seed=seed,cohort=cohort,corpus=corpus,group=(REGISTRY[i]['template'] if i in REGISTRY else coh['group'].get(i,i)) if corpus==AD else coh['org'][i],cohorts=REGISTRY.get(i,{}).get('cohorts',[]),control=control,probe=probe,states=states,changed=control!=probe,source_checks=checks,source_errors=errors,route=N.route(d) if corpus==REG else 'ad')
def historic():
    ad={};reg={};new=[];neural={}
    for r in readrows(PRE/'results/neural_transfer.jsonl.gz'):neural[r['id'],r['seed']]=r['scores']['C11']
    for r in readrows(PRE/'results/archived_scores.jsonl.gz'):
        if r['arm']=='C11':ad[r['id'],r['seed']]=r['method']
        if r['arm']=='N11':reg[r['id'],N.ROLES[1]]=r['method']
    for l in (OLD/'evidence/registration-form_score.jsonl').open():
        r=json.loads(l)
        if not r['split'].startswith('fresh_'):continue
        for k,f in r['scores']['guarded_adapt']['fields'].items():reg.setdefault((r['id'],k),[f['tp'],f['pred']-f['tp'],f['gold']-f['tp']])
    paths=[R/f'predictions_{n}.jsonl.gz' for n in range(4)]
    h={p.name:shafile(p) for p in paths}
    save(R/'prediction_freeze.json',dict(sha256=h,policy_sha256=shafile(R/'freeze.json'),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    for p in paths:
        for r in readrows(p):
            i=r['id'];s=r['seed'];k0=r['cohort'];a=r.pop('control');b=r.pop('probe');states=r.pop('states')
            g=gold(i) if k0 in ('dev','refresh') else jread(OLD/'work/store/secondary_score_labels'/(i+'.json'))
            if r['corpus']==AD:
                ref=neural[i,s] if k0 in ('dev','refresh') else ad[i,s]
                sc=RowScorer(g);out=sc.score(b) if r['changed'] else ref
                # The old cache keys refer to the same inputs and postprocessor. Verify reconstructed control exactly.
                ctl=sc.score(a);assert ctl==ref,(i,s,ctl,ref)
                r.update(gold_rows=ref['gold_rows'],scores={'C11':[ref['loss'],ref['perfect_rows']],'probe':[out['loss'],out['perfect_rows']]})
            else:
                r['fields']={}
                for k in N.ROLES:
                    sid='-1:'+k;truth=g['single'].get(k,[]);ctrl=verdict(k,dict(state='value' if a[sid]['text'] else 'legacy_empty',value=a[sid]),truth)
                    # Historical controls use on-device released augment output or its field score cache.
                    same=reg[i,k]==ctrl['n']
                    act=states.get(sid,dict(state=ctrl['state'],value=b[sid]))
                    r['fields'][k]={'current':ctrl,'probe':verdict(k,act,truth),'positive':bool(truth),'cached_equal':same}
            new.append(r)
    stream(R/'historical_scores.jsonl.gz',new)
    print('scored',len(new),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='score':historic()
    else:
        shard=int(sys.argv[1]);dest=R/f'predictions_{shard}.jsonl.gz';temp=R/f'predictions_{shard}.tmp.gz'
        stream(temp,preds(shard));temp.replace(dest);print('finished shard',shard,flush=True)
