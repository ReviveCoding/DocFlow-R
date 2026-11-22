"""Pack original Windows receipts and public blind intake, using per-piece hashes."""
from pathlib import Path
from collections import Counter
import sys,hashlib,json,zipfile,base64,csv,io,time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def read(p):return json.loads(p.read_bytes())
def sha(raw):return hashlib.sha256(raw).hexdigest()
def pack(which):
    out=ROOT/"deliverables/followup_research_20261122";out.mkdir(exist_ok=True)
    members={}
    if which=="intake":
        for n in ["public_intake.json","prospective/frame.json","prospective/downloads.json","prospective/predictions_private.json","prospective/blinded_queue.json","prospective/unlabeled_receipt.json","fcc_frame_probe.py","external.stdout","external.stderr","prospective_registration.py"]:
            p=HERE/n
            if p.is_file():members[n]=p.read_bytes()
    elif which=="exposure":
        for n in ("exposure_components.py","exposure_components.json"):
            members[n]=(HERE/n).read_bytes()
    elif which=="activation":
        for n in ("input_activation.py","input_activation.json"):
            members[n]=(HERE/n).read_bytes()
    elif which=="natural":
        for n in ("natural_registration.py","ad_frame_sources.py","ad_frame_sources.json","exposure_refs.json","natural.stdout","natural.stderr"):
            members[n]=(HERE/n).read_bytes()
        for n in ("frame.json","downloads.json","predictions_private.json","blinded_queue.json","unlabeled_receipt.json"):
            members["prospective_natural/"+n]=(HERE/"prospective_natural"/n).read_bytes()
    elif which=="ancillary":
        for n in ("measure_rereads.py","standalone_rereads.json","r3_live_audit.json"):
            members[n]=(HERE/n).read_bytes()
    elif which=="service":
        for stage,arms in [("service_receipts",["legacy","gate","skip"]),("integrated_receipts",["current","enhanced"])]:
            for n in ("policy_freeze.json",*(f"{j}-{a}.json" for j in range(10) for a in arms)):
                p=HERE/stage/n
                if not p.exists():raise RuntimeError("Not yet complete: "+str(p))
                members[stage+"/"+n]=p.read_bytes()
        for n in ("service.stdout","integrated.stdout","service.stderr","integrated.stderr","windows_service.py","integration_service.py","serving_policy.py","serving_parameters.json"):
            members[n]=(HERE/n).read_bytes()
        for n in ("reader_provenance.json","windows_ocr_runtime.json"):
            if (ROOT/"results"/n).is_file():members["r3/"+n]=(ROOT/"results"/n).read_bytes()
        for d in ("service_receipts","integrated_receipts"):
            for p in (HERE/d).glob("*.joblib"):members[f"{d}/{p.name}"]=p.read_bytes()
        import platform,os,subprocess,importlib.metadata
        stamp=lambda path:path.stat().st_mtime
        paths=["public_frame.py","public_intake.json","prospective_registration.py","prospective/unlabeled_receipt.json","natural_registration.py","prospective_natural/unlabeled_receipt.json","input_activation.py","input_activation.json"]
        pairs={}
        for stage in ("service_receipts","integrated_receipts"):
            pairs[stage]={q.name:stamp(q) for q in (HERE/stage).glob("*.json")}
        try:
            gpu=subprocess.run(["nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv,noheader"],capture_output=True,text=True,timeout=8).stdout.strip()
        except (OSError,subprocess.TimeoutExpired):gpu=None
        context={"machine":platform.node(),"os":platform.platform(),"python":sys.version,"runtime_executable":sys.executable,
                 "declared_cpu_threads_per_service":2,"logical_cpu_count":os.cpu_count(),"gpu_model_driver_memory":gpu,
                 "packages":{k:importlib.metadata.version(k) for k in ("torch","transformers","PyMuPDF","scikit-learn","numpy","scipy")},
                 "mtime_epoch_seconds":pairs,"other_study_jobs_file_times_epoch_seconds":{p:stamp(HERE/p) for p in paths if (HERE/p).exists()},
                 "timing_note":"Per-block end time is atomic receipt mtime. Public intake windows bound activity from source file write to completed output; not a profiler or a measured CPU utilization record."}
        members["benchmark_context.json"]=json.dumps(context,ensure_ascii=True,sort_keys=True).encode()

    elif which=="progress":
        result={}
        for stage in ("service_receipts","integrated_receipts"):
            rec={}
            for p in (HERE/stage).glob("*-*.json"):
                r=read(p);rec[p.stem]=[r["p95"],r["parity_count"],len(r["ids"]),r["device_interrupted"]]
            result[stage]=rec
        print(json.dumps(result));return
    else:raise ValueError(which)
    zpath=out/(which+".zip");tpath=out/(which+".tmp")
    with zipfile.ZipFile(tpath,"w",zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for n,data in sorted(members.items()):z.writestr(n,data)
    tpath.replace(zpath)
    raw=zpath.read_bytes();step=16000;parts=[]
    for j,a in enumerate(range(0,len(raw),step)):
        frag=raw[a:a+step];f=out/(which+f".{j:04d}.txt")
        f.write_text("B64="+base64.b64encode(frag).decode(),encoding="ascii")
        parts.append({"name":f.name,"bytes":len(frag),"sha256":sha(frag)})
    manifest={"name":zpath.name,"bytes":len(raw),"sha256":sha(raw),"parts":parts}
    (out/(which+".manifest.json")).write_text(json.dumps(manifest,separators=(",",":")),encoding="ascii")
    print(which,len(raw),len(parts),sha(raw))
if __name__=="__main__":pack(sys.argv[1])
