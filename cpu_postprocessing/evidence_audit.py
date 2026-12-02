from postprocess import *
from time import perf_counter
from platform import platform
from importlib.metadata import version
from statistics import median
from collections import Counter

def digest_file(path):
    with path.open("rb") as inp:return hashlib.file_digest(inp,"sha256").hexdigest()
def count_items(p):
    return Counter((sid.split(":",1)[1],v["text"],v["page"],tuple(v["box"] or []),tuple(v["words"]),v["conf"]) for sid,v in p.items() if v["text"])
def main():
    replay=json.loads((outdir/"cpu_replay.json").read_bytes())
    crop=json.loads((outdir/"crop_replay.json").read_bytes())
    result={"system":platform(),"python":sys.version,"packages":{k:version(k) for k in ["numpy","scipy","scikit-learn"]},"evidence_zip_sha256":digest_file(root/"deliverables/DocFlow_R_Final_Execution_Evidence.zip"),"source_sha256":freeze["code_sha256"],"registry_sha256":digest_file(root/"store/registry.json"),"weights":{},"data":{}}
    assert result["registry_sha256"]==freeze["data_identity"]
    for c in (AD,REG):
        for seed,arm in [(17,"oof0"),(17,"oof1"),(17,"oof2")]+[(s,"predicted_net_benefit") for s in (17,41,73)]:
            tag=f"{c}-{seed}-{arm}"
            actual=digest_file(root/f"checkpoints/{tag}.pt")
            receipt=packed(f"results/fits/{tag}.json")
            assert actual==receipt["checkpoint_sha256"]
            result["weights"][tag]=actual
        for role in ("fit","refresh","calibration","dev"):
            for i in ids_for(c,role):
                result["data"][i]={"role":role,"corpus":c,"ocr_sha256":digest_file(root/f"store/ocr/{i}.json"),"label_sha256":digest_file(root/f"store/development_labels/{i}.json")}
    _,stats,_=fit_decoder()
    durations=[]
    unchanged=0
    # Geometric re-grouping accepts cached model spans. No model execution or file IO in timed calls.
    for role in ("dev","refresh","calibration"):
        for i in ids_for(AD,role):
            for s in (17,41,73):
                p=prediction(AD,s,"predicted_net_benefit",i)
                t=perf_counter()
                q=regroup(p,registry[i]["template"],stats)
                elapsed=perf_counter()-t
                assert count_items(p)==count_items(q)
                assert {k:v for k,v in p.items() if k.startswith("-1:")}=={k:v for k,v in q.items() if k.startswith("-1:")}
                unchanged+=1
                durations.append(elapsed)
    result["isolated_cpu"]={"calls":len(durations),"documents":len(durations)//3,"invariant_calls":unchanged,"median_ms":float(np.median(durations)*1000),"p95_ms":float(np.quantile(durations,.95)*1000),"seconds_total":sum(durations)}
    for name,x in replay.items():
        if not name.startswith("ad-buy-form/"):continue
        ids=x["ids"]
        templates=[registry[i]["template"] for i in ids]
        positions = {}
        for index, template in enumerate(templates):
            positions.setdefault(template, []).append(index)
        groups = sorted(positions)
        rng=np.random.default_rng(20261121)
        sample=rng.integers(0,len(groups),size=(20000,len(groups)))
        n = np.array([len(positions[template]) for template in groups])
        doc_sample=np.random.default_rng(20261121).integers(0,len(ids),size=(20000,len(ids)))
        o=x["individuals"]
        baseline=np.mean([o[f"single{s}"]["losses"] for s in (17,41,73)],axis=0)
        res={}
        for method,arms in {"vote":["vote"],"align":[f"align{s}" for s in (17,41,73)],"prune":[f"prune{s}" for s in (17,41,73)],"vote_prune":["vote+prune"]}.items():
            v=np.mean([o[k]["losses"] for k in arms],axis=0)-baseline
            summ = np.array([sum(v[index] for index in positions[template]) for template in groups])
            res[method]={"template_clusters":len(groups),"template_cluster_95":np.quantile(summ[sample].sum(axis=1)/n[sample].sum(axis=1),[.025,.975]).tolist(),"four_posthoc_doc_98_75":np.quantile(v[doc_sample].mean(axis=1),[.00625,.99375]).tolist()}
        result[name]=res
    (outdir/"audit.json").write_text(json.dumps(result,allow_nan=False),encoding="utf8")
    print("weights verified",len(result["weights"]),"development records",len(result["data"]),"span equivalence and timing",result["isolated_cpu"])
    for k in ("ad-buy-form/dev","ad-buy-form/supplement"):print(k,result[k]["align"])
    for c in (AD,REG):print(c,"review only vs both",crop[c]["effect"]["review_only_fixed"]["paired"]["both"])
if __name__=="__main__":main()
