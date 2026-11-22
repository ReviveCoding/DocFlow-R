"""Check development splits, exposure boundaries and paired inference on fixtures."""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from paired_interval import paired_summary, PRIMARY

BASE = Path(__file__).resolve().parent


def check(condition, message):
    if not condition:
        raise ValueError(message)


def records(name):
    with (BASE/name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def must_fail(action):
    try:
        action()
    except ValueError:
        return True
    raise AssertionError("Expected refusal of invalid fixture")


def run():
    spec = json.loads((BASE/"protocol.json").read_text(encoding="utf-8"))
    meta = json.loads((BASE/"design_metadata.json").read_text(encoding="utf-8"))
    rows = records("development_folds.csv")
    short = records("short_form_development_presence.csv")
    check(len(rows)==len({r["document_id"] for r in rows})==218,"Manifest document count")
    check(Counter((r["corpus"],r["role"]) for r in rows)=={
        ("ad-buy-form","fit"):80,("ad-buy-form","acquisition"):50,
        ("registration-form","fit"):76,("registration-form","short_tune"):12},"Development roles")
    check(set(PRIMARY)==set(spec["inference"]["family"])=={a["id"] for a in spec["primary"]},
          "Primary family mismatch")
    check(math.isclose(spec["inference"]["two_sided_alpha_each"]*4,.05) and
          spec["inference"]["percentile_interval"]==[.00625,.99375] and
          spec["inference"]["resamples"]==20000,"Inference contract")
    for corpus in ("ad-buy-form","registration-form"):
        subset = [r for r in rows if r["corpus"]==corpus and r["role"]!="short_tune"]
        for key in ("split_key","r3_duplicate_group","all_source_duplicate_group","component"):
            groups = defaultdict(set)
            for r in subset:
                groups[r[key]].add(r["fold"])
            check(all(len(f)==1 for f in groups.values()),"Leakage across folds: "+key)
        fit = [r for r in subset if r["role"]=="fit"]
        target = 20 if corpus=="ad-buy-form" else 19
        check(sorted(Counter(r["fold"] for r in fit).values())==[target]*4,"Unbalanced fit folds")
    check(sorted(Counter(r["fold"] for r in rows if r["role"]=="acquisition").values())==[12,12,13,13],
          "Acquisition fold sizes")
    tune = [r for r in rows if r["role"]=="short_tune"]
    check(len({r["component"] for r in tune})==len({r["fold"] for r in tune})==12,"Short Form folds")
    avoids = meta["short_loo_exclude_from_auxiliary_fit"]
    check(set(avoids)=={r["document_id"] for r in tune},"Missing auxiliary purge map")
    for r in tune:
        expected = sorted(v["document_id"] for v in rows if v["role"]=="fit" and
                          v["corpus"]==r["corpus"] and v["component"]==r["component"])
        check(expected==avoids[r["document_id"]],"Incorrect auxiliary purge")
    check(sorted(len(v) for v in avoids.values() if v)==[2,3,3],"Auxiliary purge totals")
    check({r["document_id"] for r in short}=={r["document_id"] for r in tune},"Development presence IDs")
    check(all(len(r["source_sha256"])==64 and all(r[k] in {"0","1"} for k in
              ("foreign_principle_name","registrant_name")) for r in short),"Presence provenance")
    check(sum(int(r["foreign_principle_name"]) for r in short)==10 and
          sum(int(r["registrant_name"]) for r in short)==12,"Development label support")
    # Unequal group sizes distinguish document-weighted means from means of cluster means.
    cohort = {"a":"g1","b":"g1","c":"g2"}
    loss = [dict(contrast="AD_CELLS",document_id=i,cluster_id=g,seed=s,control_loss=1.1,
                 method_loss=1.1+delta) for i,g in cohort.items()
            for s,delta in (("17",-.1),("41",-.2),("73",-.3))] 
    for row in loss:
        if row["document_id"]=="c":
            row["method_loss"] = 1.5
    out = paired_summary(loss,"AD_CELLS",cohort)
    check(abs(out["delta_method_minus_control"])<1e-12 and
          all(math.isclose(x,y,abs_tol=1e-12) for x,y in zip(out["adjusted_98_75"],[-.2,.4])),
          "Loss fixture or pairing")
    check(paired_summary(reversed(loss),"AD_CELLS",cohort)==out,"Order dependence")
    for case in (loss[:-1],loss+loss[:1],loss[:-3]):
        must_fail(lambda: paired_summary(case,"AD_CELLS",cohort))
    wrong = [dict(r,cluster_id="g3") if r["document_id"]=="b" else r for r in loss]
    must_fail(lambda: paired_summary(wrong,"AD_CELLS",cohort))
    names=[]
    for i,g in cohort.items():
        c, m = ((1,0,0),(1,0,0)) if i=="a" else (((0,1,1),(1,0,0)) if i=="b" else ((0,1,0),(0,0,0)))
        rec=dict(contrast="REG_NAMES",document_id=i,cluster_id=g,seed="fixed")
        for arm, val in (("control",c),("method",m)):
            rec.update({arm+"_"+key:v for key,v in zip(("tp","fp","fn"),val)})
        names.append(rec)
    f = paired_summary(names,"REG_NAMES",cohort)
    check(math.isclose(f["delta_method_minus_control"],.6) and f["undefined_draws"]>0
          and f["adjusted_98_75"] is None,"Undefined F1 bootstrap denominator handling")
    names[-1].update(control_tp=1,control_fp=0,control_fn=0,method_tp=1,method_fp=0,method_fn=0)
    f = paired_summary(names,"REG_NAMES",cohort)
    check(math.isclose(f["delta_method_minus_control"],1/3) and f["undefined_draws"]==0
          and len(f["adjusted_98_75"])==2,"Micro F1 recomputation")
    invalid = [dict(r) for r in names]
    invalid[0].update(method_tp=0,method_fn=0)
    must_fail(lambda: paired_summary(invalid,"REG_NAMES",cohort))
    return {"verification":"passed","kind":"design integrity and synthetic inference checks only",
            "documents_in_development_manifest":218,"registered_primary_comparisons":4,
            "layout_or_duplicate_cross_fold_violations":0,"organization_or_duplicate_cross_fold_violations":0,
            "short_form_organizations_with_auxiliary_purge":3,"auxiliary_fit_documents_to_purge_across_loo":8,
            "checks":["roles and group membership","duplicate boundaries","seed completeness",
                      "fixed cohort and rejected omissions","fixed group mapping","unequal group sizes",
                      "input-order invariance","micro-F1 nonlinearity","undefined F1 draws",
                      "valid binary counts and common field presence"]}


if __name__=="__main__":
    result = run()
    sums = BASE/"SHA256SUMS"
    if sums.is_file():
        for line in sums.read_text(encoding="utf-8").splitlines():
            expected, name = line.split("  ", 1)
            check(hashlib.sha256((BASE/name).read_bytes()).hexdigest()==expected,"Digest mismatch for "+name)
    print(json.dumps(result,ensure_ascii=False,indent=2))
