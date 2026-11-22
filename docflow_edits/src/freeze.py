from reg_study import *
import gzip,datetime
from collections import defaultdict
def readrows(p):
    with gzip.open(p,'rt',encoding='utf8') as f:return [json.loads(l) for l in f]
def interval(rs,metrics,stat):
    g=defaultdict(list)
    for r in rs:g[r['group']].append(metrics(r))
    a=np.array([np.sum(v,axis=0) for v in g.values()]);rng=np.random.default_rng(20261122)
    draw=a[rng.integers(0,len(a),(20000,len(a)))].sum(axis=1);v=stat(draw.T)
    return dict(point=float(stat(a.sum(axis=0))),ci=np.nanquantile(v,[.00625,.99375]).tolist(),groups=len(a),undefined=int(np.sum(~np.isfinite(v))))
def ad_metrics(rs,arm):
    out={}
    for metric in ['loss','rows']:
        idx=0 if metric=='loss' else 1
        out[metric]=interval(rs,lambda r:[r['scores'][arm][idx]-r['scores']['C11'][idx],1 if idx==0 else r['gold_rows']],lambda x:x[0]/x[1])
    return out
def main():
    ad=readrows(R/'ad_development.jsonl.gz');reg=readrows(R/'reg_development.jsonl.gz')
    a=jread(R/'ad_decisions.json');res=ad_metrics(ad,'selected');regsel=jread(R/'reg_decisions.json')
    a['retain']=sum(len(set(r['scores']['selected'][2])&set(r['scores']['protect'][2])) for r in ad)/sum(r['scores']['protect'][1] for r in ad)
    passed=res['rows']['ci'][0]>.02 and res['loss']['ci'][1]<.01 and a['retain']>=.95
    roster=[]
    for c,fmt,n in [(AD,None,6),(REG,'Amendment',6),(REG,'Dissemination Report',2)]:
        ids=sorted([i for i,m in REGISTRY.items() if m['corpus']==c and m['role']=='dev' and (not fmt or m['template']==fmt)],key=lambda i:hashlib.sha256(('edit-service-v1'+i).encode()).hexdigest())
        roster+=ids[:n]
    files=[*sorted((HERE/'src').glob('*.py')),R/'ad_model.npz',R/'ad_decisions.json',R/'reg_decisions.json',PRE/'deployment/serving_parameters.json',PRE/'deployment/serving_policy.py',PRE/'design/development_folds.csv',PRE/'results/policy_freeze.json',OLD/'work/src/fields.py',OLD/'evidence/row_assignment.py',PRE/'models/cell_selector.joblib',PRE/'models/tagger_1234.npz',next((HERE.parent/'docflow_application_design').glob('*.md'))]
    save(R/'freeze.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),sha256={str(p.relative_to(HERE.parent)):shafile(p) for p in files},ad_development=res,ad_decision=a,ad_deployment=a['final'] if passed else 'C11',names=regsel['final'],registration_probe='rule111',ad_probe=a['final'],ad_fit=AD_FIT,reg_fit=REG_FIT,short_controls=SHORT,service_roster=roster,prospective={'year':2024,'frame':'FARA Amendment and FCC political order','sample_order':'sha256(DocFlow-edits-2024|ID)','gold':0,'source_labels_before_prediction':False}))
if __name__=='__main__':main()
