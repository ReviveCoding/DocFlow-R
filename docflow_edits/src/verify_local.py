from freeze import *
from collections import Counter
import gzip
def verify():
    prior={}
    with gzip.open(PRE/'cache/archived_predictions.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            v=json.loads(line)
            if v['arm']=='C11':prior[v['id'],v['seed']]=v['pred']
            if v['arm']=='N11':prior[v['id'],0]=v['value']
    a=readrows(R/'ad_development.jsonl.gz');b=readrows(R/'reg_development.jsonl.gz');p=readrows(R/'historical_scores.jsonl.gz');cnt=Counter()
    assert len(a)==len({r['id'] for r in a})==80 and len(set(r['group'] for r in a))==38
    assert len(b)==len({r['id'] for r in b})==88 and len(p)==len(set((r['id'],r['seed']) for r in p))==1921
    for ids in (AD_FIT,REG_FIT):
        for f in FOLDS:assert not {ROWINFO[i]['component'] for i in ids if fold(i)==f}&{ROWINFO[i]['component'] for i in ids if fold(i)!=f}
    for r in a:
        assert r['scores']['selected']==r['scores'][r['selected']]
        assert len(set(r['scores']['selected'][2]))==r['scores']['selected'][1]
    assert sum(r['gold_rows'] for r in a)==1261
    for f in range(4):
        for r in readrows(R/f'predictions_{f}.jsonl.gz'):
            key=r['id'],r['seed'];pre=prior.get(key)
            if pre is None:continue
            control=r['control']
            if r['corpus']==AD:
                cnt['ad_full_control_compared']+=1;cnt['ad_byte_equivalent_payload']+=int(control==pre)
            else:
                cnt['short_foreign_compared']+=1;cnt['short_payload_equal']+=int(control.get('-1:'+N.ROLES[1],val())==pre)
    assert cnt['ad_full_control_compared']==906 and cnt['short_foreign_compared']==361
    aux=readrows(R/'ad_row_diagnostics.jsonl.gz')
    cap=jread(R/'extra_audits.json')['candidate_cap'];assert cap['attempts']==cap['duplicates']+cap['unique'] and cap['unique']==cap['after']+cap['dropped']
    assert sum(len(r['gained'])-len(r['lost']) for r in aux)==208-86
    for r in p:
        if r['cohort'] in ('Dissemination Report','Short-Form'):assert not r['changed']
    save(R/'local_verification.json',dict(cache_payload_comparisons=cnt,source_groups_disjoint=True,originals=jread(R/'freeze.json')['sha256'],hist_unique_document_seed=len(p),cap_conservation=True))
    print(cnt)
if __name__=='__main__':verify()
