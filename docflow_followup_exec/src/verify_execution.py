"""Verify denominators, source seals, label masks, paired predictions and transfer integrity."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
from zipfile import ZipFile
from statistics import mean
import csv,sys,json,gzip,hashlib,math,io
ROOT=Path(__file__).resolve().parents[1];R=ROOT/"results"
def j(path):return json.loads(path.read_bytes())
def sha256bytes(data):return hashlib.sha256(data).hexdigest()
def jl(name):
    path=R/name
    with (gzip.open(path,"rt",encoding="utf8") if name.endswith(".gz") else path.open(encoding="utf8")) as f:return [json.loads(s) for s in f]
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def close(x,y):return math.isclose(x,y,rel_tol=0,abs_tol=1.e-12)
def verify(all_stages=True):
    sealed=j(R/"policy_freeze.json")
    for path,h in sealed["source_sha256"].items():assert sha(ROOT/path)==h,path
    folds=list(csv.DictReader((ROOT/"design/development_folds.csv").open()));identity={r["document_id"]:r for r in folds};assert len(identity)==len(folds)==218
    for c in ("ad-buy-form","registration-form"):
        seen=defaultdict(set)
        for v in folds:
            if v["corpus"]==c and v["role"]!="short_tune":seen[v["component"]].add(v["fold"])
        assert all(len(g)==1 for g in seen.values())
    tags=sorted(R.glob("tagger_*.json"));assert len(tags)==15
    for p in tags:
        a=j(p);assert a["sha256"]==sha(ROOT/"models"/(p.stem+".npz"));assert set(a["documents"])=={i for i,m in identity.items() if m["corpus"]=="ad-buy-form" and m["role"]=="fit" and m["fold"] in a["fit_folds"]}
    cells=jl("cell_oof.jsonl");stat=j(R/"statistics.json");oof={r["id"]:r for r in cells};assert len(oof)==80
    for arm,r in stat["cell_oof"].items():
        assert close(r["method"],mean(v["scores"][arm]["loss"] for v in cells))
        assert close(r["control"],mean(v["scores"]["C00"]["loss"] for v in cells))
        assert r["gold_rows"]==sum(v["scores"][arm]["gold_rows"] for v in cells)
        assert r["perfect_after"]==sum(v["scores"][arm]["perfect_rows"] for v in cells)
    ds=jl("row_damage.jsonl");assert {r["id"] for r in ds}==set(oof)
    for r in ds:
        assert r["perfect_still"]+r["perfect_lost"]==oof[r["id"]]["scores"]["C00"]["perfect_rows"]
        assert r["perfect_still"]+r["perfect_gained"]==oof[r["id"]]["scores"]["C11"]["perfect_rows"]
    cv=j(R/"reg_folds.json")
    for f in cv:assert f["organization"] not in {identity[i]["component"] for i in f["short_training"]+f["auxiliary_training"]}
    assert len(cv)==12
    labels=jl("label_use.jsonl.gz");paths={(r['fold'],r['seed'],r['K'],r['policy']):r for r in labels};assert len(paths)==len(labels)==288
    for f in range(1,5):
        for s in (17,41,73):
            for k in (20,40,60):
                rs=[r for r in labels if (r["fold"],r["seed"],r["K"])==(f,s,k)]
                assert len(rs)==8 and len({(r["training_stream_sha"],r["stream_token_field_pairs"],r["update_opportunities"]) for r in rs})==1
                for r in rs:
                    assert r["accepted"]==r["attempts"]==k and r["actually_exposed"]==(0 if r["policy"]=="masked" else k)
                    if k<60:continue
                    q=r["label_use"];assert len({v["query_id"] for v in q})==k and len(set(v["update_id"] for v in q))==k and {int(v["attempt_index"]) for v in q}==set(range(1,k+1))
                    for v in q:
                        i,col=v["query_id"].split("|");assert identity[i]["role"]=="acquisition" and int(identity[i]["fold"])!=f
                        assert (v["has_value"] is None) if r["policy"]=="masked" else isinstance(v["has_value"],bool)
                if k==60:
                    keys=lambda policy:[(v["query_id"],v["attempt_index"],v["update_id"]) for v in paths[f,s,k,policy]["label_use"]]
                    assert keys("future")==keys("masked")
    rot=[j(p) for p in R.glob("label_rotation_*.json")];assert len(rot)==12 and all(len(r["rows"])==180 for r in rot)
    for a in rot:
        assert len({a["train_fold"],a["query_fold"],a["future_fold"]})==3
        assert all(int(identity[i]["fold"])==a["future_fold"] for i in a["destination_ids"])
        assert all(int(identity[r["id"]]["fold"])==a["query_fold"] for r in a["rows"])
    arc=jl("archived_scores.jsonl.gz");assert len(arc)==2173 and len({r["id"] for r in arc})==757
    pred=j(R/"archived_prediction_freeze.json");assert pred["policy_sha256"]==sha(R/"policy_freeze.json") and pred["sha256"]==sha(ROOT/"cache/archived_predictions.jsonl.gz")
    assert j(R/"archived_receipt.json")["all_controls_cached"] and j(R/"archived_receipt.json")["source_predictions_sha256"]==pred["sha256"]
    for arm in ("N00","N11"):
        rec=[r for r in jl("reg_predictions.jsonl") if r["arm"]==arm];cc=[sum(r["counts"][k] for r in rec) for k in range(3)]
        assert cc==j(R/"reg_summary.json")["arms"][arm]["counts"]
    nn=jl("neural_transfer.jsonl.gz");assert len(nn)==150 and len({r["id"] for r in nn})==50
    shapes=j(R/"prospective_summary.json");assert shapes["external_labels"]==0 and shapes["quality_scores"] is None
    with ZipFile(ROOT/"device/natural.zip") as z:
        rr=json.loads(z.read("prospective_natural/predictions_private.json"));dl=json.loads(z.read("prospective_natural/downloads.json"));queue=json.loads(z.read("prospective_natural/blinded_queue.json"))
        same=sum(v["method"]==v["control"] for v in rr if v["status"]=="predicted")
        assert len(set(v["id"] for v in dl))==len(dl)==shapes["eligible"] and len(queue)==shapes["predicted"] and same==len(queue)
        assert set(q["id"] for q in queue)=={v["id"] for v in rr if v["status"]=="predicted"}
        assert all(set(v)=={"id","url","group","pdf_sha256"} for v in queue)
        assert sha256bytes(z.read("natural_registration.py"))==shapes["reader"]["source_sha256"]
    with ZipFile(ROOT/"device/activation.zip") as z:
        ac=json.loads(z.read("input_activation.json"))
        assert ac["counts"]==shapes["source_rule_counts"] and ac["source_sha256"]==sha256bytes(z.read("input_activation.py")) and ac["docs"]==len(queue)
        assert ac["labels_read"]==0 and ac["counts"]["output_equal"]==len(queue)
    short=j(R/"short_form_service.json")
    assert short["arms"]["old"]["requests"]==short["arms"]["new"]["requests"]==120 and short["arms"]["old"]["parity"]==short["arms"]["new"]["parity"]==120
    for b in range(10):
        pair=[v for v in short["records"] if v["block"]==b];assert len(pair)==2 and [r["id"] for r in pair[0]["rows"]]==[r["id"] for r in pair[1]["rows"]]
    with ZipFile(ROOT/"device/blind_annotation_kit.zip") as zz:
        for which in ("A","B","C"):
            with ZipFile(io.BytesIO(zz.read(which+".zip"))) as z:
                assert set(z.namelist())=={"official_sources.csv","labels.csv","README_KO.md"}
                rows=list(csv.DictReader(io.StringIO(z.read("labels.csv").decode("utf-8-sig"))));assert len(rows)==2*shapes["blind_docs"]
                assert all(all(not v for k,v in r.items() if k not in ("document_id","field")) for r in rows)
    dates=[sealed["utc"],pred["utc"],shapes["reader"]["date"]];assert dates==sorted(dates)
    ar=[r for r in arc if r["arm"]=="N11"];cc=[[sum(r[a][i] for r in ar) for i in range(3)] for a in ("base","method")];assert cc==stat["archived"]["names"]["counts"]
    result={"source_seal_files":len(sealed["source_sha256"]),"cpu_fit_hashes":len(tags),"development_unique":len(identity),"label_receipts":len(labels),"same_stream_groups":36,"exact_matched_full_budget_masked_runs":12,
        "singleton_label_effects":sum(len(r["rows"]) for r in rot),"archived_predictions_sha256":pred["sha256"],"held_out_group_crossfits":len(cv),"historical_unique":757,
        "new_pdf_downloads":len(dl),"blind_predictions":len(queue),"exact_control_method_output_matches_new_reg":same,"new_gold_labels":0}
    prereg=j(R/"preregistered_interval_verification.json");assert len(prereg["checks"])==12 and all(v["draws"]==20000 for v in prereg["checks"].values())
    assert prereg["original_protocol_code"]==sha(ROOT/"design/paired_interval.py")
    result["preregistered_calculator_agreements"]=len(prereg["checks"]);result["linux_short_service_matches"]=sum(v["parity"] for v in short["arms"].values())
    artifact_names=("intake","natural","service","activation","ancillary","exposure") if all_stages else ("intake","natural")
    for n in artifact_names:
        p=ROOT/"device"/(n+".zip");manifest=j(p.with_suffix(".zip.manifest.json"));assert sha(p)==manifest["sha256"] and p.stat().st_size==manifest["bytes"]
        with p.open("rb") as f:
            for chunk in manifest["parts"]:assert hashlib.sha256(f.read(chunk["bytes"])).hexdigest()==chunk["sha256"]
            assert not f.read(1)
        with ZipFile(p) as z:assert z.testzip() is None
    if all_stages:
        with ZipFile(ROOT/"device/exposure.zip") as z:
            e=json.loads(z.read("exposure_components.json"));retain=set(e["natural_representatives"]);ban=set(e["old_linked_documents"]);dups=set(e["within_component_duplicates"])
            assert len(retain)==shapes["blind_docs"] and retain|ban|dups=={v["id"] for v in dl}
            assert not retain&ban and not retain&dups and not ban&dups
            assert e["frozen_prediction_ocr_reproduced"]==len(queue) and e["eligible_orgs"]==shapes["blind_groups"]
            assert all(len(set(c)&retain)<=1 for c in e["components"])
            result["final_blind_document_representatives"]=len(retain)
        with ZipFile(ROOT/"device/service.zip") as z:
            assert sha256bytes(z.read("serving_policy.py"))==sha(ROOT/"deployment/serving_policy.py")
            assert sha256bytes(z.read("serving_parameters.json"))==sha(ROOT/"deployment/serving_parameters.json")
        live=j(R/"service_measured.json");assert live["measured_requests"]==2950 and len(live["by_block"])==50
        result["windows_api_requests"]=2950;result["windows_api_matching"]=sum(a["parity_matches"] for a in live["arms"].values())
        with ZipFile(ROOT/"device/ancillary.zip") as z:
            r3=json.loads(z.read("r3_live_audit.json"));result["r3_final_deliverables"]=r3["delivery"]
            assert r3["delivery"]["DocFlow_R_Final_Execution_Evidence.zip"]==sha(ROOT.parent/"docflow_cpu_validation/input/DocFlow_R_Final_Execution_Evidence.zip")
            assert r3["delivery"]["DocFlow_R_Final_Results_KO.md"]==sha(ROOT.parent/"docflow_result_review/source/DocFlow_R_Final_Results_KO.md")
            stored=j(ROOT.parent/"docflow_result_review/device_weight_audit.json")
            assert r3["worker"]["state"]=="completed" and "verified registered fits 36 of 36" in r3["audit_completed_fits.py"] and len(r3["matching"])==6
            assert stored["core_checked"]==36
            for key,rec in r3["files"].items():assert stored["official_files"]["results/"+key]["sha256"]==rec["sha256"]
            o=json.loads(z.read("standalone_rereads.json"));assert len(o["runs"])==53 and all(v["actual_key"]==v["expected_key"] and v["matches_reference_state"] for v in o["runs"])
            assert o["binary_sha"]==live["reader_provenance"]["binary_sha256"]
            assert all(x["matches"]==x["expected"] for x in live["independent_linux_offline"].values())
            result["original_registered_checkpoints_reaudited"]=36
            result["same_checkpoints_original_bytes"]=stored["core_bytes"]
            result["independent_linux_vs_windows_matches"]=sum(x["matches"] for x in live["independent_linux_offline"].values())
            result["standalone_physical_rereads"]=sum(v["physical"] for v in o["runs"])

        receipt=R/"execution_verification.json"
        if receipt.exists():
            previous=j(receipt);stamp=previous.pop("passed_utc")
            assert previous==result,"Existing verification receipt disagrees with the inputs"
            result["passed_utc"]=stamp
        else:
            result["passed_utc"]=datetime.now(timezone.utc).isoformat()
            receipt.write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result))
if __name__=="__main__":verify("--static" not in sys.argv)
