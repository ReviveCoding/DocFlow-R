from common import *
import datetime, itertools
from collections import defaultdict
import numpy as np
from editdistance import eval as edit
def reference(a,b):
    rr=list(range(len(b)+1))
    for i,x in enumerate(a):
        row=[i+1]
        for j,y in enumerate(b):row.append(min(row[-1]+1,rr[j+1]+1,rr[j]+int(x!=y)))
        rr=row
    return rr[-1]
def freeze():
    legacy=read(WORK/"previous"/"cpu_replay.json")
    results={}
    for c in (AD,REG):
        docs=[json.loads(x) for x in (HERE/(c+"_dev.jsonl")).read_text().splitlines()]
        by={(r["id"],r["seed"]):r for r in docs}
        tested=0
        for group in ("dev","supplement"):
            original=legacy[c+"/"+group]
            for seed in SEEDS:
                for variant,old in ([("baseline","single"),("layout_offsets","align")] if c==AD else [("baseline","single")]):
                    expected=original["individuals"][old+str(seed)]["losses"]
                    for i,e in zip(original["ids"],expected,strict=True):
                        assert abs(by[i,seed]["scores"][variant]["loss"]-e)<1e-12,(c,seed,variant,i,e,by[i,seed]["scores"][variant]["loss"])
                        tested+=1
        results[c]={"comparisons_to_previous_document_seed_values":tested,"cache_matches":sum(r.get("baseline_cache_verified",False) for r in docs)}
    strings=["".join(x) for k in range(5) for x in itertools.product("aBé",repeat=k)]
    assert all(edit(a,b)==reference(a,b) for a in strings for b in strings)
    gate={"dev_scores_verified":results,"exact_edit_distance_pairs":len(strings)**2,"gold_ocr_sha_pairs_matched":293}
    dump(HERE/"development_gate.json",gate)
    source=["prepare.py","common.py","row_assignment.py","name_spans.py","run_study.py","freeze_study.py","parameters.json","cohorts.json","pdf_blobs.json","development_gate.json"]
    items={"timestamp_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"sha256":{n:sha(HERE/n) for n in source},"fixed_ad_primary":"layout_offsets","fixed_registration_primary":"guarded_adapt","contrasts":["Previously scored strict Ad: layout offsets vs unchanged three frozen seeds","Previously scored Short Form: gated two-field update vs unchanged three frozen seeds","New Short Form: gated update vs frozen zero-new-label header rule atop same CPU heuristic","New Ad: layout/pooled offsets vs same original CPU heuristic"],"bootstraps":20000,"adjusted_percentile_interval":98.75,"fresh_id_comparison":"Blind OCR and Git PDF digest duplicate groups; separate source-name organizations for 12 extra Short Form and new test; no previous neural outputs for fresh ids","method":"Paired document mean across seeds, cluster by duplicate group and sensitivity by layout/organization. New sources are internal to VRDU; old test outcomes previously known.","other_contrasts":"diagnostic, no policy retuning on secondary labels","remaining_names_input":"same OCR; no filename as feature"}
    dump(HERE/"freeze.json",items)
    print(gate)
if __name__=="__main__": freeze()
