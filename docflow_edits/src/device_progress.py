import json
from pathlib import Path
from collections import Counter
p=Path(__file__).resolve().parent;r=p/'integrated_receipts'
out=[]
for f in sorted(r.glob('*.json')):
    if f.name=='policy_freeze.json':continue
    a=json.loads(f.read_bytes());t=a['action_tally']
    out.append(dict(name=f.stem,v=a.get('wire_version',1),parity=a['parity_count'],calls=len(a['ids']),intersection=sum(len(set(v['review_ids'])&set(v.get('action_states',{}))) for v in t.values()),interrupted=a['device_interrupted'],p95=a['p95']))
print(json.dumps(dict(blocks=out,public=[v.name for v in (p/'public').glob('*.json')],device_zip=(p/'device_evidence.zip').exists()),separators=(',',':')))
