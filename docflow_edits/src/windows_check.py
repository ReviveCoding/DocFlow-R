"""Run the pinned Windows service with three OCR adoption policies on development only."""
from pathlib import Path
import sys,os,json,time,hashlib,subprocess,random

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PRIOR=ROOT/"followup_exec_20261122"
sys.path.append(str(PRIOR))
OUT=HERE/"integrated_receipts"
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/"src"))
SOURCE="24d8ead2e67edc3b75815e57863397da6544defc84c2b4209eafaa531322a148"
def save(p,d):
    temp=p.with_suffix(".tmp");temp.write_text(json.dumps(d,allow_nan=False),encoding="utf8");temp.replace(p)
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def initialize():
    import joblib
    sys.path.insert(0,str(ROOT/"analysis_cpu_20261122_02"))
    from crop_acceptance import train_gate
    from data import AD,REG
    receipt={}
    for c in (AD,REG):
        p=OUT/(c+".joblib")
        model,rec=train_gate(c);joblib.dump(model,p);receipt[c]={"hash":h(p),"training":rec}
    save(OUT/"policy_freeze.json",{"reader":"R3 device profile, eng PSM6","gates":receipt,"worker_sha":h(Path(__file__)),"service_sha":SOURCE,"arms":["current","enhanced"],"whitelist":"OCR source subsequence in crop and positive estimated gain, review IDs unchanged","seed":17})
def child(block,arm):
    os.environ["DOCFLOW_ROOT"]=str(ROOT)
    from data import read,RES,AD,REG,load_labels
    rf=read(OUT/"policy_freeze.json")
    assert rf["worker_sha"]==h(Path(__file__)) and h(ROOT/"src/profile_neural.py")==SOURCE
    import joblib
    models={c:joblib.load(OUT/(c+".joblib")) for c in (AD,REG)}
    old_cuda=os.environ.get("CUDA_VISIBLE_DEVICES")
    sys.path.insert(0,str(ROOT/"analysis_cpu_20261122_02"))
    from crop_acceptance import features
    if old_cuda is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=old_cuda
    from policy import apply_actions
    from fields import norm,center
    from bundle_service import sha
    from guard import device
    import numpy as np
    mode=os.environ.get("DF_DEVICE","cuda")
    os.environ["DF_SHARED_GPU"]="1" if mode=="cuda" else "0"
    if mode=="cuda":
        while True:
            obs=device()
            if not obs["foreign_compute"] and obs["temperature"]<86 and obs["free_mib"]>4800:break
            print("WAIT_SHARED_GPU",json.dumps(obs),flush=True);time.sleep(30)
    original= (ROOT/"src/profile_neural.py").read_text(encoding="utf8")
    source=original.replace('g = load_labels(i, "dev")','g = load_labels(i, "dev")')
    def change(before,after):
        nonlocal source
        if source.count(before)!=1:raise ValueError("Source mismatch: "+before[:65])
        source=source.replace(before,after)
    change("which = roster()","which = ordered()")
    change("after, events = apply_actions(m, d, ss, pr, ass, g)","after, events = intervene(m, d, ss, pr, ass, g)")
    change("return time.perf_counter() - t, sha(data[\"prediction\"])","return time.perf_counter() - t, sha(data[\"prediction\"])")
    change("samples = [call(j, i) for j, i in enumerate(which)]","samples=[]\n            for j,i in enumerate(which):\n                cpu0=time.process_time(); w,hashval=call(j,i); samples.append((w,hashval)); accounting.append((i,time.process_time()-cpu0))")
    change('"cold": cold,','"arm": arm_name, "block": block_num, "cpu_times":accounting, "action_tally": action_tally, "cold": cold,')
    counts={"calls":0,"changed":0,"accepted":0,"source_backed_accepts":0,"reviews":0}
    perdoc={};current={};account=[]
    def intervene(m,d,ss,pr,assign,g):
        if arm=="skip":assign=[a for a in assign if a[0]!="crop"]
        after,ev=apply_actions(m,d,ss,pr,assign,g);lookup={x["sid"]:x for x in ss}
        review_ids=[];call_n=0;changed=0;accept=0;proven=0
        for event in ev:
            sid=event["sid"]
            if event["action"]=="review":review_ids.append(sid);continue
            call_n+=event.get("physical",0);v=after[sid];o=pr[sid]
            if norm(v["text"])==norm(o["text"]):continue
            changed+=1
            if arm in ("current","enhanced"):
                page=v["page"]; box=v["box"]
                inds=[] if not box else [j for j,w in enumerate(d["pages"][page]) if
                    box[0]<=center(w[1])[0]<=box[2] and box[1]<=center(w[1])[1]<=box[3]]
                wanted=norm(v["text"]).split();stream=[norm(d["pages"][page][j][0]) for j in inds]
                idx=next((j for j in range(len(stream)-len(wanted)+1) if wanted and stream[j:j+len(wanted)]==wanted),None)
                if idx is None or models[m["corpus"]].predict([features(d,lookup[sid],o,v["text"])])[0]<=0:
                    after[sid]=o
                else:
                    after[sid]=dict(v,words=inds[idx:idx+len(wanted)]);accept+=1;proven+=1
            else:accept+=1
        rec={"physical":call_n,"changed":changed,"accepted":accept,"proven":proven,"review_ids":review_ids}
        perdoc[d["id"]]=rec
        # IO metadata must not make a semantically identical offline call differ.
        from serving_policy import with_review_protection
        import live_policy
        original_after=after.copy()
        if arm=="enhanced":
            after,states,elapsed=live_policy.apply(d,after,review_ids,ad="old_rule",probe=True)
        else:
            stamp=time.perf_counter();after=with_review_protection(d,after,review_ids,True);elapsed=time.perf_counter()-stamp;states={}
        assert all(after.get(s)==original_after.get(s) for s in review_ids)
        from fields import box_union
        checks=0
        for key,rec0 in states.items():
            v0=rec0.get("evidence") or rec0.get("value")
            if not v0 or not v0.get("text"):continue
            words=d["pages"][v0["page"]];ix=v0["words"]
            assert ix and " ".join(words[t][0] for t in ix)==v0["text"] and list(box_union([words[t][1] for t in ix]))==v0["box"],(d["id"],key)
            checks+=1
        rec.update(post_seconds=elapsed,action_states=states,source_checks=checks)
        return after,[{k:v for k,v in e.items() if k!="physical"} for e in ev]
    source_file=ROOT/"src/profile_neural.py"
    ns={"__name__":"docflow_instrumented","__file__":str(source_file),"intervene":intervene,"arm_name":arm,"block_num":block,"accounting":account,"action_tally":perdoc}
    exec(compile(source,str(source_file),"exec"),ns)
    ids=json.loads((HERE/"freeze.json").read_bytes())["service_roster"];assert set(ids)<=set(ns["roster"]());random.Random(20261122+block).shuffle(ids);ns["ordered"]=lambda:ids
    data=ns["run_path"](True,False,"visual_text_prefix_plus_serialization")
    # Offline API reference uses identical model predictions saved by R3 on these dev requests.
    from policy import actions,scores
    from data import load_document
    from fields import slots
    from network import key_for
    from data import STORE
    import tempfile
    scratch=tempfile.TemporaryDirectory(dir=OUT,prefix="offline-")
    os.environ["DF_RERUN_ROOT"]=scratch.name
    meta=read(STORE/"registry.json");calc={};live=dict(perdoc)
    routers={c:joblib.load(ROOT/"checkpoints"/(key_for(c,17,"predicted_net_benefit")+"-router.joblib")) for c in (AD,REG)}
    for i in ids:
        c=meta[i]["corpus"];d=load_document(i);ss=slots(d)
        pr=read(RES/"predictions"/key_for(c,17,"predicted_net_benefit")/(i+".json"))
        ass=actions(scores(d,ss,pr,routers[c],17),"predicted_net_benefit")
        after,events=intervene(meta[i],d,ss,pr,ass,load_labels(i,"dev"))
        sem=[{k:v for k,v in e.items() if k not in ("seconds","cache_id")} for e in events]
        calc[i]=sha({"predictions":after,"actions":sem})
    data["action_tally"]=live
    data["state_parity"]=sum(live[i]["action_states"]==perdoc[i]["action_states"] for i in ids)
    data["offline_hashes"]=[calc[i] for i in ids]
    data["parity_count"]=sum(a==b for a,b in zip(data["hashes"],data["offline_hashes"]))
    data["device"]=mode
    scratch.cleanup()
    save(OUT/(str(block)+"-"+arm+".json"),data)
def main():
    os.environ["DOCFLOW_ROOT"]=str(ROOT)
    reader_file=ROOT/"results/reader_provenance.json"
    private=ROOT/"tools/ocr/Library/bin/tesseract.exe"
    if private.exists():
        os.environ["DF_TESSERACT"]=str(private)
        os.environ["PATH"]=str(private.parent)+os.pathsep+os.environ.get("PATH","")
        lang=next((ROOT/"tools/ocr").rglob("eng.traineddata"),None)
        if lang:os.environ["TESSDATA_PREFIX"]=str(lang.parent)
    if len(sys.argv)>1:
        if sys.argv[1]=="init":initialize()
        else:child(int(sys.argv[1]),sys.argv[2])
        return
    import msvcrt
    holder=(OUT/"worker.lock").open("a+b")
    if not holder.tell():holder.write(b"0");holder.flush()
    holder.seek(0)
    try:msvcrt.locking(holder.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:
        print("Existing study worker owns lock",flush=True);return
    from data import read
    assert (PRIOR/"integrated_receipts"/"9-enhanced.json").is_file()
    exe=str(Path(sys.executable).resolve());runner=str(Path(__file__).resolve())
    if not (OUT/"policy_freeze.json").exists():
        import shutil
        old=PRIOR/"integrated_receipts"
        before=read(old/"policy_freeze.json")
        for c,g in before["gates"].items():
            src=old/(c+".joblib")
            assert h(src)==g["hash"]
            shutil.copyfile(src,OUT/src.name)
        save(OUT/"policy_freeze.json",dict(before,worker_sha=h(Path(__file__)),candidate="shadow rule both fields",selection=h(HERE/"freeze.json")))
    for b in range(10):
        order=["current","enhanced"] if b%2==0 else ["enhanced","current"]
        for arm in order:
            path=OUT/(str(b)+"-"+arm+".json")
            if path.exists():continue
            print("START",b,arm,flush=True)
            subprocess.run([exe,"-u",runner,str(b),arm],check=True)
            assert len(read(path)["ids"])==len(json.loads((HERE/"freeze.json").read_bytes())["service_roster"])
    print("COMPLETED",flush=True)
if __name__=="__main__":main()
