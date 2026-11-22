"""Assemble the complete evidence and independently verify every member against its source."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
from hashlib import sha256,file_digest
import json,sys,os
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT.parent;D=ROOT/"release"
REPORT="DocFlow_R_Followup_Experimental_Results_KO.md"
ARCH="DocFlow_R_Followup_Execution_Evidence.zip"
def digest(p):
    with p.open("rb") as f:return file_digest(f,"sha256").hexdigest()
def files(d):
    for p in sorted(d.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and not any(x.startswith("superseded") for x in p.parts) and not p.name.endswith((".tmp",".pyc")):yield p
def fixed():
    for sub in ["docflow_cpu_validation/work","docflow_cpu_validation/evidence","docflow_cpu_validation/input","docflow_followup_exec/cache","docflow_followup_exec/design","docflow_followup_exec/models"]:
        for p in files(BASE/sub):yield p,p.relative_to(BASE).as_posix()
    for n in ["DocFlow_R_Final_Results_KO.md","DocFlow_R_CPU_Postprocessing_Evidence_20261122.zip","DocFlow_R_CPU_Validation_Report_KO.md","DocFlow_R_CPU_Improvement_Analysis_KO.md"]:
        p=BASE/"docflow_result_review/source"/n;yield p,p.relative_to(BASE).as_posix()
    p=BASE/"docflow_followup_design/DocFlow_R_Followup_Experimental_Protocol.zip";yield p,p.name
    for n in ["device_weight_audit.json","device_backup_receipt.json"]:
        p=BASE/"docflow_result_review"/n;yield p,p.relative_to(BASE).as_posix()
def later():
    for sub in ["src","deployment","results","logs"]:
        for p in files(ROOT/sub):yield p,p.relative_to(BASE).as_posix()
    for p in sorted((ROOT/"device").glob("*")):
        if p.is_file() and (p.name.endswith(".zip") or p.name.endswith(".manifest.json")):yield p,p.relative_to(BASE).as_posix()
    for n in ["README_KO.md","verify_archive.py",REPORT]:yield D/n,n
def add(z,pairs,manifest):
    for p,n in pairs:
        if n in manifest:raise ValueError("duplicate "+n)
        manifest[n]=digest(p)
        if p.suffix in (".gz",".zip",".npz",".png",".bz2",".xz"):method=ZIP_STORED
        else:method=ZIP_DEFLATED
        z.write(p,n,compress_type=method,compresslevel=4 if method==ZIP_DEFLATED else None)
def build(phase):
    tmp=D/"bundle.pending.zip";index=D/"fixed_manifest.json"
    if phase=="static":
        manifest={}
        with ZipFile(tmp,"w",allowZip64=True) as z:add(z,fixed(),manifest)
        index.write_text(json.dumps(manifest),encoding="utf8");print("Static source files",len(manifest),tmp.stat().st_size);return
    if not (ROOT/"results/execution_verification.json").exists():raise ValueError("no final verified evidence")
    manifest=json.loads(index.read_bytes())
    with ZipFile(tmp,"a",allowZip64=True) as z:
        if set(z.namelist())!=set(manifest):raise ValueError("static archive diverged; rebuild in scratch")
        add(z,later(),manifest)
        z.writestr("SHA256SUMS","".join(f"{manifest[n]}  {n}\n" for n in sorted(manifest)),compress_type=ZIP_DEFLATED,compresslevel=5)
    with ZipFile(tmp) as z:
        assert len(z.namelist())==len(set(z.namelist()))==len(manifest)+1
        for n,h in manifest.items():
            with z.open(n) as stream:assert file_digest(stream,"sha256").hexdigest()==h,n
        assert sha256(z.read(REPORT)).hexdigest()==digest(D/REPORT)
    tmp.replace(D/ARCH)
    receipt={"report":{"file":REPORT,"bytes":(D/REPORT).stat().st_size,"sha256":digest(D/REPORT)},
             "evidence":{"file":ARCH,"bytes":(D/ARCH).stat().st_size,"sha256":digest(D/ARCH)},"member_hashes_checked":len(manifest),"report_matches_embedded":True}
    (D/"release_receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf8");print(json.dumps(receipt))
if __name__=="__main__":build(sys.argv[1])
