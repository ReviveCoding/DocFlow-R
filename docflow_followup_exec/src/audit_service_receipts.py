"""Recompute paired live-service latency from original Windows per-request receipts."""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
from collections import Counter
import json,gzip,random,numpy as np
ROOT=Path(__file__).resolve().parents[1]
def j(z,name):return json.loads(z.read(name))
def quant(x,q):return float(np.quantile(x,q))
def run():
    result={"measured_requests":0,"total_warmups":0,"cold_starts_excluded":0,"arms":{},"pairs":{},"by_block":{}}
    record={}
    with ZipFile(ROOT/"device/service.zip") as z:
        for folder,arms in [("service_receipts",("legacy","gate","skip")),("integrated_receipts",("current","enhanced"))]:
            frozen=j(z,folder+"/policy_freeze.json");file="windows_service.py" if folder=="service_receipts" else "integration_service.py"
            assert frozen["worker_sha"]==sha256(z.read(file)).hexdigest()
            for c,m in frozen["gates"].items():assert m["hash"]==sha256(z.read(folder+"/"+c+".joblib")).hexdigest()
            for b in range(10):
                ids=None;review=None
                for arm in arms:
                    raw=j(z,f"{folder}/{b}-{arm}.json");record[b,arm]=raw
                    assert raw["arm"]==arm and raw["block"]==b and raw["device"]=="cuda"
                    assert len(raw["ids"])==len(set(raw["ids"]))==59
                    assert len(raw["times"])==len(raw["hashes"])==len(raw["offline_hashes"])==len(raw["cpu_times"])==59
                    assert [a[0] for a in raw["cpu_times"]]==raw["ids"]
                    assert np.isclose(quant(raw["times"],.95),raw["p95"]) and min(raw["times"])>0
                    assert raw["parity_count"]==sum(x==y for x,y in zip(raw["hashes"],raw["offline_hashes"]))
                    if ids is None:ids=raw["ids"];review={i:q["review_ids"] for i,q in raw["action_tally"].items()}
                    else:assert raw["ids"]==ids and {i:q["review_ids"] for i,q in raw["action_tally"].items()}==review
                    result["by_block"][str(b)+"/"+arm]={"requests":len(ids),"cold":raw["cold"],"p50":quant(raw["times"],.5),"p95":raw["p95"],"p99":quant(raw["times"],.99),"parity":raw["parity_count"],"cuda_mib":raw["peak_cuda_mib"],"interrupted":raw["device_interrupted"]}
                    result["measured_requests"]+=len(ids);result["total_warmups"]+=3;result["cold_starts_excluded"]+=1
                orig=list(record[0,arms[0]]["ids"])
                assert set(orig)==set(ids)
            logs=z.read("service.stdout" if folder=="service_receipts" else "integrated.stdout").decode("utf8","replace").splitlines()
            observed=[line.strip().split() for line in logs if line.strip().startswith("START ")]
            for b in range(10):
                desired=(list(arms) if b%2==0 else list(reversed(arms)))
                assert [v[2] for v in observed if int(v[1])==b][-len(arms):]==desired
        for b in range(10):assert record[b,"current"]["ids"]==record[b,"gate"]["ids"]
        if "r3/reader_provenance.json" in z.namelist():result["reader_provenance"]=j(z,"r3/reader_provenance.json")
        if "r3/windows_ocr_runtime.json" in z.namelist():result["windows_ocr_runtime"]=j(z,"r3/windows_ocr_runtime.json")
        for arm in ("legacy","gate","skip","current","enhanced"):
            rs=[record[b,arm] for b in range(10)];times=np.concatenate([r["times"] for r in rs]);cpu=np.array([v for r in rs for i,v in r["cpu_times"]])
            counts=Counter()
            for r in rs:
                for i,v in r["action_tally"].items():
                    counts.update({k:v[k] for k in ("physical","changed","accepted","proven")});counts["review"]+=len(v["review_ids"])
            result["arms"][arm]={"requests":len(times),"p50":quant(times,.5),"p95":quant(times,.95),"p99":quant(times,.99),"mean_block_p95":float(np.mean([r["p95"] for r in rs])),
               "cold_mean":float(np.mean([r["cold"] for r in rs])),"parity_matches":sum(r["parity_count"] for r in rs),"interrupted_blocks":sum(bool(r["device_interrupted"]) for r in rs),
               "completed_pairs_review_identical":True,"failed_requests":int(len(times)!=590),"cpu_process_seconds":float(sum(cpu)),"cpu_process_median_seconds":quant(cpu,.5),"peak_device_mib":float(max(r["peak_cuda_mib"] for r in rs)),"actions":dict(counts)}
        for old,new in (("legacy","gate"),("legacy","skip"),("skip","gate"),("current","enhanced")):
            before=np.array([record[b,old]["p95"] for b in range(10)]);after=np.array([record[b,new]["p95"] for b in range(10)])
            ind=np.random.default_rng(20261122).integers(0,10,(10000,10));rat=after[ind].mean(1)/before[ind].mean(1);lower,upper=np.quantile(rat,[.025,.975])
            complete=not(result["arms"][old]["interrupted_blocks"] or result["arms"][new]["interrupted_blocks"])
            result["pairs"][old+"/"+new]={"point":float(after.mean()/before.mean()),"ci95":[float(lower),float(upper)],"replicates":10000,"blocks":10,"all_uninterrupted":complete,"latency_pass":bool(complete and upper<=1.1)}
            diffs=[]
            for b in range(10):diffs.append(sum(x!=y for x,y in zip(record[b,old]["hashes"],record[b,new]["hashes"])))
            result["pairs"][old+"/"+new]["between_policy_hash_differences_by_block"]=diffs
        with gzip.open(ROOT/"results/linux_offline_service_hashes.jsonl.gz","rt",encoding="utf8") as file:
            refs={(r["document_id"],r["arm"]):r["sha256"] for r in map(json.loads,file)}
        assert len(refs)==295
        result["independent_linux_offline"]={arm:{"matches":sum(refs[i,arm]==y for b in range(10) for i,y in zip(record[b,arm]["ids"],record[b,arm]["hashes"])),"expected":590} for arm in result["arms"]}
        ctx=j(z,"benchmark_context.json");result["machine"]=ctx
        stamps=ctx["other_study_jobs_file_times_epoch_seconds"];windows=[]
        for start,end in (("public_frame.py","public_intake.json"),("prospective_registration.py","prospective/unlabeled_receipt.json"),("natural_registration.py","prospective_natural/unlabeled_receipt.json"),("input_activation.py","input_activation.json")):
            if start in stamps and end in stamps and stamps[start]<=stamps[end]:windows.append((stamps[start],stamps[end]))
        quiet={}
        for stage,arms in (("service_receipts",("legacy","gate","skip")),("integrated_receipts",("current","enhanced"))):
            span=ctx["mtime_epoch_seconds"][stage];prev=span["policy_freeze.json"];quiet[stage]=[]
            for b in range(10):
                for arm in arms:assert span[f"{b}-{arm}.json"]>=prev
                end=max(span[f"{b}-{arm}.json"] for arm in arms)
                if not any(max(prev,lo)<=min(end,hi) for lo,hi in windows):quiet[stage].append(b)
                prev=end
        result["nonoverlap_sensitivity"]={}
        for key in result["pairs"]:
            old,new=key.split("/");inds=quiet["integrated_receipts" if old=="current" else "service_receipts"]
            sensitivity={"blocks":inds,"proxy":"Receipt file times outside project public-intake bounds; no independent host load log"}
            if inds:
                bef=np.array([record[b,old]["p95"] for b in inds]);aft=np.array([record[b,new]["p95"] for b in inds]);sensitivity["point"]=float(aft.mean()/bef.mean())
            result["nonoverlap_sensitivity"][key]=sensitivity
    p=ROOT/"results/service_measured.json";p.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print("Live requests",result['measured_requests'],"pairs",[(k,v['point'],v['ci95']) for k,v in result['pairs'].items()])
if __name__=="__main__":run()
