"""Build opt-in API response semantics. Preserve the legacy v1 result and request timings."""
from pathlib import Path
import hashlib,json,os,shutil,sys
P=Path(__file__).resolve().parent;runner=P/'windows_check.py'
old=runner.read_bytes();s=old.decode('utf-8-sig')
oldline='return after,[{k:v for k,v in e.items() if k!="physical"} for e in ev]'
new='''events_out=[{k:v for k,v in e.items() if k!="physical"} for e in ev]
        if arm=="enhanced":events_out.append({"action":"document_postprocess","version":2,"fields":states})
        return after,events_out'''
if oldline in s:
    assert s.count(oldline)==1
    if (P/'integrated_receipts').is_dir():
        runfreeze=P/'integrated_receipts/policy_freeze.json';rf=json.loads(runfreeze.read_bytes())
        assert hashlib.sha256(old).hexdigest()==rf['worker_sha']
        archive=P/'superseded_wire_v1';archive.mkdir(exist_ok=True)
        shutil.copy2(runner,archive/runner.name);shutil.copy2(runfreeze,archive/runfreeze.name)
    s=s.replace(oldline,new).replace('data["device"]=mode','data["device"]=mode\n    data["wire_version"]=2')
    temp=runner.with_suffix('.upgrade');temp.write_bytes(s.encode());temp.replace(runner)
    if (P/'integrated_receipts').is_dir():
        rf['worker_sha']=hashlib.sha256(runner.read_bytes()).hexdigest();rf['wire_version']=2
        t=runfreeze.with_suffix('.upgrade');t.write_text(json.dumps(rf),encoding='utf8');t.replace(runfreeze)
