from pathlib import Path
import json,base64,hashlib,zipfile
w=Path(__file__).resolve().parents[1]/'work';d=w/'transport';meta=json.loads((d/'manifest.json').read_bytes())
target=w/'device_evidence.zip';off=0
with target.open('wb') as f:
    for p in sorted(d.glob('[0-9]*.json')):
        r=json.loads(p.read_bytes());b=base64.b64decode(r['data'],validate=True);assert off==r['offset'] and r['bytes']==len(b) and hashlib.sha256(b).hexdigest()==r['sha256'];f.write(b);off+=len(b)
assert off==meta['bytes'] and hashlib.sha256(target.read_bytes()).hexdigest()==meta['sha256']
with zipfile.ZipFile(target) as z:assert z.testzip() is None
print('verified',off,meta['sha256'])
