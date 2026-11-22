from common import *
import platform
def main():
    old=read(WORK/"previous"/"audit.json")
    frozen=packed("results/finish_freeze.json")
    verified={}
    for n,h in old["weights"].items():
        receipt=packed("results/fits/"+n+".json")
        assert receipt["checkpoint_sha256"]==h
        verified[n]={"frozen_weight_sha256":h,"optimizer_updates":receipt["optimizer_updates"]}
    sources={k:hashlib.sha256(ARCHIVE.read("src/"+k)).hexdigest() for k in old["source_sha256"]}
    assert sources==old["source_sha256"]
    srcs={k:sha(WORK/"src"/k) for k in ("data.py","ocr_identity.py","fields.py","statistics_report.py","vrdu/match_utils.py","vrdu/benchmark_utils.py")}
    for k,h in srcs.items(): assert h==frozen["code_sha256"][k]
    summary=packed("results/verified_final_summary.json")
    assert summary["verified_core_fits"]==36 and summary["all_deltas_and_intervals_recomputed"] is True
    dump(HERE/"source_receipts.json",{"public_repository":"google-research-datasets/vrdu","public_commit":"04a4df7ac5cc694e51c48115c03fe428f0e240cc","raw_datasets":read(HERE/"cohorts.json")["raw_hash"],"original_final_archive_sha256":sha(INPUT/"DocFlow_R_Final_Execution_Evidence.zip"),"previous_cpu_archive_sha256":"e022011dc640630fec63a765e37842289c02607eed62a16ba99d4ebeea781398","weight_receipt_and_prior_device_sha256_agreement":verified,"actual_weight_bytes_read_on_this_host":False,"original_all_fits":summary["verified_core_fits"],"source_bytes_sha256":sources,"loaded_score_files":srcs,"label_counts":summary["label_counts"],"neural_service_original":summary["neural_service"],"reader_original":summary["reader"]["reader"]})
if __name__=="__main__":main()
