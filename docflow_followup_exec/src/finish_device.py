"""Finish evidence after the study workers release the shared measurement device."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,subprocess,sys,time,os
HERE=Path(__file__).resolve().parent
R=HERE.parent
PY=R/"runtime/Scripts/python.exe"
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def run(*args):
    done=subprocess.run([str(PY),"-u",*map(str,args)],capture_output=True,cwd=R,env=dict(os.environ,PYTHONIOENCODING="utf-8"),text=True,encoding="utf8",errors="replace")
    if done.returncode:raise RuntimeError(str(args)+done.stderr[-2000:])
    return done.stdout
def summary(path):
    obj=json.loads(path.read_bytes())
    return {"sha256":sha(path),"bytes":path.stat().st_size,"structure":list(obj)[:18] if isinstance(obj,dict) else {"records":len(obj)}}
def audit():
    res=R/"results"
    p=HERE/"r3_live_audit.json"
    if p.exists():return
    out={"utc":datetime.now(timezone.utc).isoformat(),"worker":json.loads((res/"worker_status.json").read_bytes()),"files":{}}
    for name in ("finish_freeze.json","final/ad-buy-form.json","final/registration-form.json","final_delivery_receipt.json","verified_final_summary.json"):
        out["files"][name]=summary(res/name)
    for name in ("fits","matching"):
        out[name]=[q.name for q in sorted((res/name).rglob("*.json"))]
    out["logs"]=[q.name for q in sorted((R/"logs").glob("*.log"))]
    for prog in ("read_study_progress.py","audit_completed_fits.py"):out[prog]=run(R/"tools"/prog)
    out["delivery"]={q.name:sha(q) for q in [R/"deliverables/DocFlow_R_Final_Results_KO.md",R/"deliverables/DocFlow_R_Final_Execution_Evidence.zip"]}
    temp=p.with_suffix(".tmp");temp.write_text(json.dumps(out,ensure_ascii=False),encoding="utf8");temp.replace(p)
if __name__=="__main__":
    import msvcrt
    holder=(HERE/"delivery.lock").open("a+b")
    if not holder.tell():holder.write(b"0");holder.flush()
    holder.seek(0)
    try:msvcrt.locking(holder.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:sys.exit(0)
    exp=R/"deliverables/followup_research_20261122"
    while not (HERE/"prospective_natural/unlabeled_receipt.json").exists():time.sleep(8)
    if not (exp/"natural.manifest.json").exists():print(run(HERE/"device_evidence.py","natural"),flush=True)
    while not all((HERE/f"{f}/{i}-{a}.json").exists() for f,arms in [("service_receipts",("gate","legacy","skip")),("integrated_receipts",("current","enhanced"))] for i in range(10) for a in arms):time.sleep(12)
    if not (exp/"service.manifest.json").exists():print(run(HERE/"device_evidence.py","service"),flush=True)
    print(run(HERE/"measure_rereads.py"),flush=True)
    audit()
    if not (exp/"ancillary.manifest.json").exists():print(run(HERE/"device_evidence.py","ancillary"),flush=True)
