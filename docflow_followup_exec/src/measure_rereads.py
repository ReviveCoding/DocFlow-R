"""Time the actual isolated Windows OCR calls on identical seed-17 development requests."""
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime,timezone
from collections import Counter
import os,sys,time,json,hashlib
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    output=HERE/"standalone_rereads.json"
    if output.exists():return
    os.environ.update(DOCFLOW_ROOT=str(PROJECT),CUDA_VISIBLE_DEVICES="",OMP_THREAD_LIMIT="1")
    binary=PROJECT/"tools/ocr/Library/bin/tesseract.exe"
    if binary.exists():
        os.environ["DF_TESSERACT"]=str(binary);os.environ["PATH"]=str(binary.parent)+os.pathsep+os.environ.get("PATH","")
        lang=next((PROJECT/"tools/ocr").rglob("eng.traineddata"),None)
        if lang:os.environ["TESSDATA_PREFIX"]=str(lang.parent)
    sys.path.insert(0,str(PROJECT/"src"))
    from data import read,load_document,STORE,RES,AD,REG
    from fields import reread,slots
    from network import key_for
    import subprocess,random
    use=[]
    for c in (AD,REG):
        evidence=read(RES/f"evaluations/dev/{c}-17-predicted_net_benefit-predicted_net_benefit-11.json")["documents"]
        for i,q in sorted(evidence.items()):
            for e in q["actions"]:
                if e["action"]=="crop":use.append((c,i,e))
    random.Random(20261122).shuffle(use);metadata=read(STORE/"registry.json");rows=[]
    with TemporaryDirectory(prefix="reread-",dir=HERE) as temp:
        os.environ["DF_RERUN_ROOT"]=temp
        for c,i,prev in use:
            d=load_document(i);sid=prev["sid"];ss={s["sid"]:s for s in slots(d)};base=read(RES/"predictions"/key_for(c,17,"predicted_net_benefit")/(i+".json"))
            before=time.perf_counter();value,event=reread(d,metadata[i],ss[sid],base[sid]);elapsed=time.perf_counter()-before
            rows.append({"id":i,"corpus":c,"sid":sid,"elapsed_seconds":elapsed,"ocr_seconds":event.get("seconds"),"physical":event["physical"],
                         "state":event["state"],"matches_reference_state":event["state"]==prev["state"],"expected_key":prev.get("cache_id"),"actual_key":event.get("cache_id")})
    result={"data":"seed-17 development only; dedicated empty OCR cache; CPU runtime separate from HTTP suites","finished":datetime.now(timezone.utc).isoformat(),"binary_sha":sha(binary) if binary.is_file() else None,
            "version":subprocess.run([str(binary),"--version"],capture_output=True,text=True).stdout.splitlines()[0],"runs":rows}
    tmp=output.with_suffix(".tmp");tmp.write_text(json.dumps(result),encoding="utf8");tmp.replace(output)
    print("Standalone measured",len(rows),sum(q["physical"] for q in rows),flush=True)
if __name__=="__main__":main()
