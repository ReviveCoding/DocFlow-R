import hashlib,json,zipfile,shutil,sys
from pathlib import Path
from collections import Counter
here=Path(__file__).resolve().parent
root=here.parent
def digest(b):return hashlib.sha256(b).hexdigest()
def generate():
    output={}
    with zipfile.ZipFile(root/"deliverables/DocFlow_R_Final_Execution_Evidence.zip") as z:
        for c in ("ad-buy-form","registration-form"):
            choices=["predicted_net_benefit","random","uncertainty_boundary","raw_confidence","calibrated_error_risk"] if c=="ad-buy-form" else ["predicted_net_benefit","raw_confidence"]
            for seed in (17,41,73):
                rows={m:json.loads(z.read(f"results/queries/{c}-{seed}-{m}.json")) for m in choices}
                valid=lambda row:row["status"] in {"present","absent"}
                K=min(sum(map(valid,q["ledger"])) for q in rows.values())
                for m,q in rows.items():
                    ok=[x for x in q["ledger"] if valid(x)]
                    assert len(ok)==q["K_obtained"]
                    accepted=ok[:K]
                    stop=next(j+1 for j,x in enumerate(q["ledger"]) if x is accepted[-1])
                    output[f"{c}/{seed}/{m}"]={"all_attempts":len(q["ledger"]),"all_valid":len(ok),"all_present":sum(x["status"]=="present" for x in ok),"K_common":K,"attempts_to_common":stop,"present_at_common":sum(x["status"]=="present" for x in accepted),"source_documents_at_common":len({x["id"] for x in accepted})}
    return output
if __name__=="__main__":
    raw=generate()
    (here/"acquisition_mix.json").write_text(json.dumps(raw,indent=2),encoding="utf8")
    orig=root/"deliverables/DocFlow_R_CPU_Analysis_Evidence_20261122.zip"
    dst=root/"deliverables/DocFlow_R_CPU_Postprocessing_Evidence_20261122.zip"
    assert digest(orig.read_bytes())=="b3c57b0741b51e07049d58d0c91e68ad46b8d48ee4ffbf37c3fb74cc7be6c0ca"
    with zipfile.ZipFile(orig) as z:offset=z.start_dir;manifest=digest(z.read("manifest.json"))
    items={f:(here/f).read_bytes() for f in ("acquisition_audit.py","acquisition_mix.json")}
    items["acquisition_manifest.json"]=json.dumps({"original_manifest_sha256":manifest,"sha256":{f:digest(b) for f,b in items.items()}}).encode()
    if not dst.exists():
        shutil.copyfile(orig,dst)
        with zipfile.ZipFile(dst,"a",compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
            for name,b in items.items():z.writestr(name,b)
    with zipfile.ZipFile(dst) as z:
        assert z.testzip() is None and all(z.read(k)==v for k,v in items.items())
    b=dst.read_bytes()
    assert orig.read_bytes()[:offset]==b[:offset]
    print(json.dumps({"file":dst.name,"offset":offset,"size":len(b),"sha256":digest(b)}))
