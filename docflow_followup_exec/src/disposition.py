"""Build a machine-readable distinction between measured, frozen and unscored results."""
from pathlib import Path
import json
P=Path(__file__).resolve().parents[1];R=P/"results"
def get(n):return json.loads((R/n).read_bytes())
if __name__=="__main__":
    st=get("statistics.json");new=get("prospective_summary.json");live=get("service_measured.json");sr=get("short_form_service.json");se=get("policy_freeze.json")
    decision={
      "stage":"completed feasible evaluation; independent adjudicated quality values unavailable",
      "additional_gpu_training_fits":0,"new_cpu_tagger_fits":15,"old_r3_primary_training_fits":36,
      "historically_exposed_unique_documents":get("archived_receipt.json")["documents"],
      "primary":{"AD_CELLS":{"frozen":se["arms"]["AD_CELLS"],"development":st["cell_oof"]["C11"],"frozen_neural_development":st["neural"]["dev"]["C11"],"new_advertising_pdfs_obtained":0,"external_score":None,"reason":"No verified 2024 original order files under the frozen public sampling frame; no independent double annotations"},
                 "REG_NAMES":{"frozen":se["arms"]["REG_NAMES"],"development":st["names_oof"]["N11"],"historical":st["archived"]["names"],"new_pdfs_predicted":new["predicted"],"new_groups":new["predicted_groups"],"primary_blind_roster":new["blind_docs"],"primary_blind_organizations":new["blind_groups"],"identical_full_outputs":new["source_rule_counts"]["output_equal"],"changed_values":0,"external_absolute_F1":None,"paired_F1_difference_algebraically_identified":0,"human_annotation_based_score":None,"reason":"Every candidate and control prediction on the frozen 588 documents is identical; field correctness and the natural absence rate have not been independently annotated"},
                 "AD_ROWS":{"frozen":se["arms"]["AD_ROWS"],"development":st["row_oof"],"external_score":None,"reason":"Pre-specified development improvement gate failed"},
                 "AD_LABELS":{"frozen":se["arms"]["AD_LABELS"],"development":st["label_oof"]["60"]["future"],"external_score":None,"reason":"Pre-specified development improvement gate failed"}},
      "services":{"windows_paired":live["pairs"],"windows_parity":[sum(r["parity_matches"] for r in live["arms"].values()),live["measured_requests"]],"linux_short_ocr_input":sr["arms"],"human_workflow_minutes":None},
      "label_control":{"unlabeled_new_document_queue":new["blind_docs"],"independent_human_raters":0,"adjudications":0,"externally_scored_new_docs":0,"new_test_gold_reads":0}}
    assert all(decision["primary"][k]["frozen"]["advance"]==expected for k,expected in [("AD_CELLS",True),("REG_NAMES",True),("AD_ROWS",False),("AD_LABELS",False)])
    (R/"study_disposition.json").write_text(json.dumps(decision,ensure_ascii=False,indent=2),encoding="utf8")
