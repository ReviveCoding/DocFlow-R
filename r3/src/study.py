"""Execute checkpointed, matched DocFlow-R runs. The final seal is created after development and bundle hashes."""

from collections import defaultdict, Counter
from pathlib import Path
from functools import lru_cache
import argparse, datetime, joblib, math, os, statistics, sys, time
import numpy as np
from data import *
from fields import *
from policy import (
    POLICIES,
    SELECTORS,
    acquire,
    actions,
    apply_actions,
    calibration_items,
    errtruth,
    fit_shared,
    panel,
    refresh,
    scores,
)
from network import (
    CHECK,
    decode,
    document_frame,
    get_model,
    key_for,
    path_for,
    pilot,
    prefix_files,
    train,
)
from statistics_report import official, ci, calib
import torch

REGISTRY = read(STORE / "registry.json")


def ids(c, role):
    return sorted(
        (i for i, x in REGISTRY.items() if x["corpus"] == c and x["role"] == role),
        key=lambda i: digest("study-order" + i),
    )


def where(c, seed, arm):
    return RES / "predictions" / key_for(c, seed, arm)


def select_rows(c, role):
    return [REGISTRY[i] for i in ids(c, role)]


def fit_marker(c, seed, arm):
    return RES / "fits" / (key_for(c, seed, arm) + ".json")


def infer(c, seed, arm, which, device, geometry=False):
    key = arm + ("-geometry" if geometry else "")
    folder = where(c, seed, key)
    missing = [i for i in which if not (folder / (i + ".json")).exists()]
    if missing:
        model = get_model(c, seed, torch.device(device), path_for(c, seed, arm))
        model.eval()
        for i in missing:
            if REGISTRY[i]["role"] == "final" and not (RES / "finish_freeze.json").exists():
                raise PermissionError("sealed final")
            error = None
            fixed = read(STORE / "prefix" / i / "index.json")
            if fixed.get("failed"):
                error = fixed.get("error", "fixed input preprocessing failure")
            else:
                for attempt in range(2):
                    try:
                        prediction, _ = decode(model, i, device, geometry=geometry)
                        error = None
                        break
                    except (RuntimeError, ValueError, OSError) as exc:
                        error = repr(exc)
                        if torch.device(device).type == "cuda":
                            torch.cuda.empty_cache()
            if error is not None:
                if REGISTRY[i]["role"] != "final":
                    raise RuntimeError(f"{i} preprocessing or inference failed: {error}")
                doc, frame = document_frame(i)
                prediction = {s["sid"]: val(page=s["page"], p=0.0) for s in frame}
                write(
                    folder / "failures" / (i + ".json"),
                    {"error": error, "scored_as_empty": True},
                )
            write(folder / (i + ".json"), prediction)
        del model
    return {i: read(folder / (i + ".json")) for i in which}


def pan(c, seed, arm, preds, seq):
    out = []
    for i in seq:
        p = RES / "panels" / key_for(c, seed, arm) / (i + ".json")
        if not p.exists():
            write(p, panel(REGISTRY[i], preds[i]))
        out.extend(read(p))
    return out


def oof(c, device):
    target = CHECK / (c + "-shared.joblib")
    if target.exists():
        return joblib.load(target)
    trainids = ids(c, "fit")
    groups = sorted(
        {REGISTRY[i]["duplicate_group"] for i in trainids},
        key=lambda v: digest("17fold" + v),
    )
    fold = {g: j % 3 for j, g in enumerate(groups)}
    rows = []
    for j in range(3):
        held = [i for i in trainids if fold[REGISTRY[i]["duplicate_group"]] == j]
        fit = sorted(set(trainids) - set(held))
        arm = "oof" + str(j)
        train(c, 17, arm, fit, dev=device)
        pred = infer(c, 17, arm, held, device)
        rows.extend(pan(c, 17, arm, pred, held))
    shared = fit_shared(rows)
    joblib.dump(shared, target.with_suffix(".part"))
    os.replace(target.with_suffix(".part"), target)
    write(
        RES / "panel_support" / (c + ".json"),
        {
            "rows": len(rows),
            "documents": len(trainids),
            "real_crops": sum(r["crop"]["logical"] for r in rows),
            "review_resolved": sum(r["review_resolved"] for r in rows),
            "crop_harms": sum(r["gains"]["crop"] < 0 for r in rows),
            "review_harms": sum(r["gains"]["review"] < 0 for r in rows),
        },
    )
    return shared


def bundle(c, seed, arm, shared, device):
    out = CHECK / (key_for(c, seed, arm) + "-router.joblib")
    manifest = RES / "bundles" / (key_for(c, seed, arm) + ".json")
    if out.exists() and manifest.exists():
        return joblib.load(out)
    rr = ids(c, "refresh")
    cal = ids(c, "calibration")
    pred = infer(c, seed, arm, rr + cal, device)
    px = pan(c, seed, arm, pred, rr)
    ex = []
    for i in cal:
        ex.extend(calibration_items(REGISTRY[i], pred[i]))
    router = refresh(shared, px, ex)
    joblib.dump(router, out.with_suffix(".tmp"))
    os.replace(out.with_suffix(".tmp"), out)
    write(
        manifest,
        {
            "model": sha_file(path_for(c, seed, arm)),
            "calibrator_for": sha_file(path_for(c, seed, arm)),
            "router_for": sha_file(path_for(c, seed, arm)),
            "calibrator_and_router": sha_file(out),
            "code": {
                p.name: sha_file(p)
                for p in (BASE / "src").glob("*.py")
                if p.name
                in [
                    "network.py",
                    "fields.py",
                    "data.py",
                    "policy.py",
                    "cache.py",
                    "token_windows.py",
                ]
            },
            "model_and_preprocess": read(RES / "preoutcome_controls.json")["model_sha256"],
            "schema": sha_file(IN / c / "meta.json"),
            "reader": "Tesseract English PSM6",
            "caps": [1, 1],
        },
    )
    return router


def evaluate_cohort(
    c,
    seed,
    arm,
    roster,
    device,
    router=None,
    policy="keep_original",
    cap=(1, 1),
    geometry=False,
    *,
    prepared=None,
):
    name = (
        key_for(c, seed, arm)
        + ("-geometry" if geometry else "")
        + "-"
        + policy
        + f"-{cap[0]}{cap[1]}"
    )
    role = "final" if REGISTRY[roster[0]]["role"] == "final" else "dev"
    out = RES / "evaluations" / role / (name + ".json")
    if out.exists():
        existing = read(out)
        if set(roster) == set(existing["documents"]):
            return existing
        raise ValueError("evaluation roster mismatched")
    if prepared is None:
        pred, point_cache = infer(c, seed, arm, roster, device, geometry), None
    else:
        pred, point_cache = prepared()
    rows = {}
    after = {}
    gold = {}
    cal_y = []
    cal_r = []
    cal_m = []
    cal_offsets = {}
    for i in roster:
        offset = len(cal_y)
        meta = REGISTRY[i]
        d, ss = document_frame(i)
        g = load_labels(i, meta["role"], final=role == "final")
        gold[i] = g
        if point_cache is not None and i in point_cache:
            points = point_cache[i]
        else:
            points = scores(d, ss, pred[i], router, seed) if router else []
            if point_cache is not None:
                point_cache[i] = points
        failure_file = (
            where(c, seed, arm + ("-geometry" if geometry else "")) / "failures" / (i + ".json")
        )
        failed = failure_file.is_file()
        assign = actions(points, policy, cap) if policy != "keep_original" and not failed else []
        changed, events = apply_actions(meta, d, ss, pred[i], assign, g)
        after[i] = changed
        sc = doc_score(d, ss, changed, g, detailed=True)
        mp = row_mapping(d, ss, g)
        rawp = {p["sid"]: p for p in points}
        fl = Counter()
        iou = []
        fc = Counter()
        project = {}
        for s in ss:
            sid = s["sid"]
            q = label_for(s, g, mp)
            before = errtruth(d, s, pred[i][sid], q)
            now = errtruth(d, s, changed[sid], q)
            if before is None:
                continue
            fl["fixed"] += int(before and not now)
            fl["harmed"] += int(not before and now)
            fc["eligible"] += 1
            fc["correct"] += 1 - now
            for name_ in [
                ("critical" if weight(s["key"]) == 3 else "ordinary"),
                ("repeated" if s["row"] >= 0 else "singleton"),
                ("missing_evidence" if not pred[i][sid].get("box") else "has_evidence"),
            ]:
                entry = project.setdefault(name_, [0, 0])
                entry[0] += 1
                entry[1] += 1 - now
            if q["values"]:
                aa = changed[sid]
                b = aa.get("box")
                candidates = []
                for v in q["values"]:
                    if b is None or v["page"] != aa["page"]:
                        continue
                    r = [1000 * x for x in v["box"]]
                    inter = max(0, min(b[2], r[2]) - max(b[0], r[0])) * max(
                        0, min(b[3], r[3]) - max(b[1], r[1])
                    )
                    union = (b[2] - b[0]) * (b[3] - b[1]) + (r[2] - r[0]) * (r[3] - r[1]) - inter
                    candidates.append(inter / union if union > 0 else 0.0)
                iou.append(max(candidates, default=0.0))
            if points:
                cal_y.append(1 - before)
                cal_r.append(pred[i][sid]["conf"])
                cal_m.append(1 - rawp[sid]["calibrated_error_risk"])
        rows[i] = {
            "score": sc,
            "actions": events,
            "pipeline_failed": failed,
            "transitions": dict(fl),
            "eligible_slots": dict(fc),
            "field_slices": project,
            "evidence_iou_sum": sum(iou),
            "evidence_iou_count": len(iou),
            "pages": len(d["pages"]),
            "template": meta["template"],
            "words": meta["count"],
        }
        cal_offsets[i] = (offset, len(cal_y))
    by_cohort = {}
    cal_by_cohort = {}
    if role == "final":
        for tag in sorted({k for i in roster for k in REGISTRY[i]["cohorts"]}):
            sub = [i for i in roster if tag in REGISTRY[i]["cohorts"]]
            by_cohort[tag] = official(c, sub, {i: after[i] for i in sub}, {i: gold[i] for i in sub})
            ix = [j for i in sub for j in range(*cal_offsets[i])]
            if ix:
                yy = np.asarray(cal_y)[ix]
                cal_by_cohort[tag] = {
                    "raw": calib(np.asarray(cal_r)[ix], yy),
                    "calibrated": calib(np.asarray(cal_m)[ix], yy),
                }
    res = {
        "official_by_cohort": by_cohort,
        "calibration_by_cohort": cal_by_cohort,
        "documents": rows,
        "mean_loss": float(np.mean([x["score"]["loss"] for x in rows.values()])),
        "official": official(c, roster, after, gold),
        "calibration": {"raw": calib(cal_r, cal_y), "calibrated": calib(cal_m, cal_y)}
        if cal_y
        else None,
    }
    write(out, res)
    return res


def evaluate_development_policies(c, seed, dev, device, router):
    # A completed evaluation returns before resolving these development-only inputs.
    @lru_cache(maxsize=1)
    def prepared():
        return infer(c, seed, "v0", dev, device), {}

    for method in POLICIES:
        evaluate_cohort(c, seed, "v0", dev, device, router, method, prepared=prepared)
    for cap in ((0, 0), (1, 0), (0, 1)):
        for method in (
            "raw_confidence",
            "calibrated_error_risk",
            "predicted_net_benefit",
        ):
            evaluate_cohort(c, seed, "v0", dev, device, router, method, cap, prepared=prepared)
    for method in ("weighted_risk", "benefit_review_first"):
        evaluate_cohort(c, seed, "v0", dev, device, router, method, prepared=prepared)


def seed_work(c, seed, device, shared):
    fit = ids(c, "fit")
    acq = ids(c, "acquisition")
    dev = ids(c, "dev")
    train(c, seed, "v0", fit, dev=device)
    router = bundle(c, seed, "v0", shared, device)
    acc_pred = infer(c, seed, "v0", acq, device)
    evaluate_development_policies(c, seed, dev, device, router)
    evaluate_cohort(c, seed, "v0", dev, device, None, geometry=True)
    arms = (
        list(SELECTORS) + ["continuation"]
        if c == AD
        else ["raw_confidence", "predicted_net_benefit"]
    )
    hashes = []
    sets = {}
    for arm in arms:
        labels = {}
        if arm != "continuation":
            p = RES / "queries" / (key_for(c, seed, arm) + ".json")
            if p.exists():
                r = read(p)
                labels = r["labels"]
            else:
                labels, events, k = acquire(
                    select_rows(c, "acquisition"), acc_pred, router, arm, seed
                )
                write(
                    p,
                    {
                        "labels": labels,
                        "ledger": events,
                        "K_target": k,
                        "K_obtained": sum(map(len, labels.values())),
                        "matched": sum(map(len, labels.values())) == k,
                    },
                )
            sets[arm] = {(i, sid) for i, a in labels.items() for sid in a}
        fitrow = train(c, seed, arm, fit, acq, labels, device)
        hashes.append(
            (
                fitrow["forward_sha256"],
                fitrow["optimizer_updates"],
                fitrow["nonpadding_tokens"],
            )
        )
        router1 = bundle(c, seed, arm, shared, device) if arm == "predicted_net_benefit" else None
        evaluate_cohort(c, seed, arm, dev, device, router1)
        if router1:
            for method in POLICIES[1:]:
                evaluate_cohort(c, seed, arm, dev, device, router1, method)
    assert len(set(hashes)) == 1
    if c == AD and seed == 17:
        ids_chosen = sets["predicted_net_benefit"]
        true_labels = read(RES / "queries" / (key_for(c, seed, "predicted_net_benefit") + ".json"))[
            "labels"
        ]
        pseudo = defaultdict(dict)
        audit = Counter()
        for i, sid in sorted(ids_chosen):
            v = acc_pred[i][sid]
            ss = {s["sid"]: s for s in document_frame(i)[1]}
            key = ss[sid]["key"]
            g = true_labels[i][sid]
            pseudo[i][sid] = {
                "status": "present" if v["text"] else "absent",
                "values": [
                    {
                        "text": v["text"],
                        "page": v["page"],
                        "box": [z / 1000 for z in v["box"]],
                        "words": v["words"],
                    }
                ]
                if v["text"] and v["box"]
                else [],
            }
            audit["total"] += 1
            audit["same_status"] += int(pseudo[i][sid]["status"] == g["status"])
            audit["pseudo_correct"] += int(errtruth(document_frame(i)[0], ss[sid], v, g) == 0)
            audit["oracle_span_usable"] += int(any(x["words"] for x in g["values"]))
            audit["pseudo_span_usable"] += int(any(x["words"] for x in pseudo[i][sid]["values"]))
        fitrow = train(c, seed, "same_ids_pseudo_labels", fit, acq, pseudo, device)
        assert fitrow["forward_sha256"] == hashes[0][0]
        pp = evaluate_cohort(c, seed, "same_ids_pseudo_labels", dev, device)
        oracle = evaluate_cohort(c, seed, "predicted_net_benefit", dev, device)
        write(
            RES / "same_ids_label_quality.json",
            {
                "seed": seed,
                "acquired_ids_equal": True,
                "forward_sha256": hashes[0][0],
                "K": len(ids_chosen),
                "audit": dict(audit),
                "dev_pseudo_loss": pp["mean_loss"],
                "dev_existing_gold_loss": oracle["mean_loss"],
                "human_minutes": None,
            },
        )
    J = {a: {b: len(x & y) / max(1, len(x | y)) for b, y in sets.items()} for a, x in sets.items()}
    write(
        RES / "matching" / (key_for(c, seed, "all") + ".json"),
        {
            "same_forward_schedule": hashes[0],
            "selector_jaccard": J,
            "unique_source_documents": {a: len({i for i, _ in x}) for a, x in sets.items()},
            "K": {a: len(x) for a, x in sets.items()},
        },
    )


def choose(c, seeds, device):
    dev = ids(c, "dev")
    immediate = ["raw_confidence", "calibrated_error_risk", "random", "keep_original"]
    sel = read(RES / "preoutcome_controls.json")["C2_tie_order"] if c == AD else ["raw_confidence"]

    def loss(arm, method):
        return float(
            np.mean(
                [evaluate_cohort(c, s, arm, dev, device, None, method)["mean_loss"] for s in seeds]
            )
        )

    return {
        "immediate": min(immediate, key=lambda m: loss("v0", m)),
        "selector": min(sel, key=lambda m: loss(m, "keep_original")),
        "dev_immediate": {m: loss("v0", m) for m in immediate},
        "dev_selector": {m: loss(m, "keep_original") for m in sel},
    }


def freeze(seeds, device):
    settings = {c: choose(c, seeds, device) for c in (AD, REG)}
    files = [
        p for f in ("bundles", "fits", "matching", "queries") for p in (RES / f).glob("*.json")
    ]
    assert len(list((RES / "matching").glob("*.json"))) == 2 * len(seeds)
    sources = [
        "cache.py",
        "network.py",
        "supervision.py",
        "fields.py",
        "ocr_identity.py",
        "policy.py",
        "data.py",
        "statistics_report.py",
        "study.py",
        "token_windows.py",
        "resource_receipt.py",
        "profile_neural.py",
        "final_evidence.py",
        "bundle_service.py",
        "vrdu/benchmark_utils.py",
        "vrdu/match_utils.py",
    ]
    code = {p: sha_file(BASE / "src" / p) for p in sources}
    support = {}
    for c in (AD, REG):
        target = read(RES / "preoutcome_controls.json")["K_per_arm"][c]
        arm_k = {s: read(RES / "matching" / (key_for(c, s, "all") + ".json"))["K"] for s in seeds}
        treatment_ok = all(m["predicted_net_benefit"] == target for m in arm_k.values())
        support[c] = {
            "C1": True,
            "C2": all(all(v == target for v in m.values()) for m in arm_k.values()),
            "C3": treatment_ok,
            "C4": treatment_ok if c == AD else None,
            "K_by_seed": arm_k,
        }
    out = {
        "code_sha256": code,
        "support": support,
        "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "settings": settings,
        "seeds": seeds,
        "data_identity": sha_file(STORE / "registry.json"),
        "bound": {str(p.relative_to(RES)): sha_file(p) for p in files},
        "final_previously_opened": False,
    }
    write(RES / "finish_freeze.json", out)
    return out


def final(seeds, device):
    if not (RES / "neural_profile_results.json").exists():
        raise RuntimeError("serving study incomplete")
    f = read(RES / "finish_freeze.json")
    assert f["seeds"] == seeds and sha_file(STORE / "registry.json") == f["data_identity"]
    for name, h in f["bound"].items():
        assert sha_file(RES / name) == h
    for name, h in f["code_sha256"].items():
        assert sha_file(BASE / "src" / name) == h
    for c in (AD, REG):
        if (RES / "final" / (c + ".json")).is_file():
            continue
        primary = [i for i in ids(c, "final") if "utl" in REGISTRY[i]["cohorts"]]
        complete = ids(c, "final")
        select = f["settings"][c]
        allrows = {}
        for s in seeds:
            arms = ["v0"] + (
                list(SELECTORS) + ["continuation"]
                if c == AD
                else ["raw_confidence", "predicted_net_benefit"]
            )
            for arm in arms:
                rt = (
                    joblib.load(CHECK / (key_for(c, s, arm) + "-router.joblib"))
                    if arm in ("v0", "predicted_net_benefit")
                    else None
                )
                methods = POLICIES if rt else ["keep_original"]
                for method in methods:
                    allrows[(s, arm, method)] = evaluate_cohort(
                        c, s, arm, complete, device, rt, method
                    )
        table = {}
        for cohort in sorted({k for i in complete for k in REGISTRY[i]["cohorts"]}):
            roster = [i for i in complete if cohort in REGISTRY[i]["cohorts"]]
            delta = []
            armmeans = {}
            for s in seeds:

                def vals(arm, method):
                    return np.array(
                        [allrows[(s, arm, method)]["documents"][i]["score"]["loss"] for i in roster]
                    )

                d = [
                    vals("v0", "predicted_net_benefit") - vals("v0", select["immediate"]),
                    vals("predicted_net_benefit", "keep_original")
                    - vals(select["selector"], "keep_original"),
                    vals("predicted_net_benefit", "keep_original") - vals("v0", "keep_original"),
                ]
                if c == AD:
                    d.append(
                        vals("predicted_net_benefit", "keep_original")
                        - vals("continuation", "keep_original")
                    )
                delta.append(np.stack(d, axis=-1))
                for ss, aa, mm in allrows:
                    if s == ss:
                        armmeans.setdefault(aa + "/" + mm, []).append(float(vals(aa, mm).mean()))
            D = np.mean(delta, axis=0)
            density = [REGISTRY[i]["count"] / max(1, REGISTRY[i]["pages"]) for i in ids(c, "fit")]
            cuts = np.quantile(density, [1 / 3, 2 / 3])
            slices = defaultdict(list)
            for j, i in enumerate(roster):
                meta = REGISTRY[i]
                slices["template/" + meta["template"]].append(j)
                slices["pages/" + str(min(meta["pages"], 3))].append(j)
                slices[
                    "density/" + str(np.searchsorted(cuts, meta["count"] / max(1, meta["pages"])))
                ].append(j)
                slices["ocr_quality/unavailable"].append(j)
            templates = {REGISTRY[i]["template"] for i in roster}
            table[cohort] = {
                "paired": ci(roster, D, REGISTRY),
                "seed_losses": armmeans,
                "n_seeds": len(seeds),
                "slice_deltas": {
                    name: {"n": len(ix), "mean": D[ix].mean(axis=0).tolist()}
                    for name, ix in slices.items()
                },
                "leave_one_template_out": {
                    t: D[[j for j, i in enumerate(roster) if REGISTRY[i]["template"] != t]]
                    .mean(axis=0)
                    .tolist()
                    for t in templates
                    if any(REGISTRY[i]["template"] != t for i in roster)
                },
                "official_f1_by_seed_arm": {
                    f"{s}/{a}/{m}": {
                        key: val["official_by_cohort"][cohort][key]
                        for key in ("micro_f1", "macro_f1")
                    }
                    for (s, a, m), val in allrows.items()
                },
            }
        for cohort, cell in table.items():
            cond = [f["support"][c]["C" + str(j + 1)] for j in range(len(cell["paired"]["mean"]))]
            cell["equal_budget_support"] = cond
            cell["paired"]["registered_claims_eligible"] = [
                bool(ok and cohort == "utl" and c == AD and len(seeds) == 3) for ok in cond
            ]
            for flag in ("superior", "practical"):
                if flag in cell["paired"]:
                    cell["paired"][flag] = [
                        bool(v and ok)
                        for v, ok in zip(
                            cell["paired"][flag],
                            cell["paired"]["registered_claims_eligible"],
                        )
                    ]
        write(RES / "final" / (c + ".json"), table)


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["models", "final"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", default="17,41,73")
    args = ap.parse_args()
    seeds = list(map(int, args.seeds.split(",")))
    if args.stage == "models":
        if not (RES / "resource_receipt.json").exists():
            raise RuntimeError("train-only measurement receipt not present")
        for c in (AD, REG):
            shared = oof(c, args.device)
            for seed in seeds:
                seed_work(c, seed, args.device, shared)
        if not (RES / "finish_freeze.json").exists():
            freeze(seeds, args.device)
    else:
        final(seeds, args.device)
        if not (RES / "final_delivery_receipt.json").is_file():
            from final_evidence import package_verified_results

            package_verified_results()


if __name__ == "__main__":
    run()
