"""Learn signed gains from held-out training predictions. Select and query one field at a time."""

from collections import defaultdict, Counter
from functools import lru_cache
from itertools import product
import json, math
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from data import *
from fields import *

POLICIES = (
    "keep_original",
    "random",
    "raw_confidence",
    "calibrated_error_risk",
    "predicted_net_benefit",
)
SELECTORS = (
    "random",
    "raw_confidence",
    "calibrated_error_risk",
    "uncertainty_boundary",
    "predicted_net_benefit",
)


def feature(doc, s, v):
    p = s["page"]
    ww = doc["pages"][p]
    box = v.get("box")
    cx, cy = center(box) if box else (0, 0)
    return [
        float(v["conf"]),
        int(bool(v["text"])),
        int(box is not None),
        cx / 1000,
        cy / 1000,
        (box[2] - box[0]) / 1000 if box else 0,
        len(v["text"]) / 80,
        min(12, len(v["words"])) / 12,
        math.log1p(len(ww)) / 8,
        math.log1p(len(doc["pages"])),
        p / max(1, len(doc["pages"]) - 1),
        int(s["row"] >= 0),
        int(weight(s["key"]) == 3),
        int(s["anchor"] >= 0),
    ] + [int(s["key"] == k) for k in schema(doc["corpus"])]


def errtruth(doc, s, v, l):
    if l is None:
        return None
    return int(
        bool(v["text"])
        if l["status"] == "absent"
        else not match(s["key"], v["text"], l["values"], doc["corpus"])
    )


def sampled(doc, ss, pred, salt):
    ranked = sorted(
        ss, key=lambda s: (pred[s["sid"]]["conf"], digest(salt + "tie" + doc["id"] + s["sid"]))
    )
    for b in np.array_split(np.arange(len(ss)), 3):
        if not len(b):
            continue
        n = min(len(b), 2)
        idx = sorted(b.tolist(), key=lambda j: digest(salt + doc["id"] + ranked[j]["sid"]))[:n]
        for j in idx:
            yield ranked[j], len(b) / n


def panel(meta, pred):
    i = meta["id"]
    doc = load_document(i)
    ss = slots(doc)
    gold = load_labels(i, meta["role"])
    mapping = row_mapping(doc, ss, gold)
    base = doc_score(doc, ss, pred, gold)["loss"]
    items = []
    for s, w in sampled(doc, ss, pred, "panel17"):
        sid = s["sid"]
        orig = pred[sid]
        l = label_for(s, gold, mapping)
        crop, info = reread(doc, meta, s, orig)
        rev = queried_value(orig, l)
        gains = {}
        for a, new in [("crop", crop), ("review", rev)]:
            pred[sid] = new
            gains[a] = (
                base - doc_score(doc, ss, pred, gold)["loss"]
                if orig["text"] != new["text"]
                else 0.0
            )
        pred[sid] = orig
        items.append(
            {
                "id": i,
                "sid": sid,
                "x": feature(doc, s, orig),
                "w": w,
                "error": errtruth(doc, s, orig, l),
                "gains": gains,
                "crop": info,
                "review_resolved": l is not None,
                "base_loss": base,
            }
        )
    return items


def calibration_items(meta, pred):
    doc = load_document(meta["id"])
    ss = slots(doc)
    g = load_labels(meta["id"], meta["role"])
    mp = row_mapping(doc, ss, g)
    return [
        (feature(doc, s, pred[s["sid"]]), y)
        for s in ss
        if (y := errtruth(doc, s, pred[s["sid"]], label_for(s, g, mp))) is not None
    ]


def logit_model(X, Y, w=None):
    if not len(Y):
        raise ValueError("no assessed calibration samples")
    if len(set(Y)) < 2:
        return float(np.average(Y, weights=w))
    return LogisticRegression(C=1.0, max_iter=1000, random_state=17).fit(
        np.asarray(X), Y, sample_weight=w
    )


def rawlog(model, X):
    if isinstance(model, float):
        return np.repeat(math.log((model + 1e-6) / (1 - model + 1e-6)), len(X))
    return np.asarray(model.decision_function(X)).reshape(-1)


def proba(model, X):
    return 1 / (1 + np.exp(-np.clip(rawlog(model, X), -30, 30)))


def fit_shared(panel_rows):
    rows = [r for r in panel_rows if r["error"] is not None]
    out = {
        "risk": logit_model(
            [r["x"] for r in rows], [r["error"] for r in rows], [r["w"] for r in rows]
        )
    }
    for a in ("crop", "review"):
        rs = [r for r in panel_rows if a != "crop" or r["crop"]["logical"]]
        if not rs:
            raise ValueError("missing action support " + a)
        out[a] = GradientBoostingRegressor(
            n_estimators=64, max_depth=2, learning_rate=0.05, random_state=17
        ).fit([r["x"] for r in rs], [r["gains"][a] for r in rs], sample_weight=[r["w"] for r in rs])
    return out


def refresh(shared, rows, cal):
    out = {"shared": shared}
    for a in ("crop", "review"):
        rs = [r for r in rows if a != "crop" or r["crop"]["logical"]]
        xx = [r["x"] for r in rs]
        yy = np.array([r["gains"][a] for r in rs]) - shared[a].predict(xx)
        out[a] = Ridge(alpha=1.0).fit(xx, yy, sample_weight=[r["w"] for r in rs])
    X, Y = zip(*cal)
    pre = rawlog(shared["risk"], np.asarray(X))[:, None]
    out["cal"] = logit_model(pre, Y)
    return out


def scores(doc, ss, pred, router, seed):
    if not ss:
        return []
    X = np.asarray([feature(doc, s, pred[s["sid"]]) for s in ss])
    shared = router["shared"]
    err = proba(router["cal"], rawlog(shared["risk"], X)[:, None])
    crop = shared["crop"].predict(X) + router["crop"].predict(X)
    review = shared["review"].predict(X) + router["review"].predict(X)
    out = []
    for j, s in enumerate(ss):
        v = pred[s["sid"]]
        crop_ok = roi_for(doc, s, v) is not None
        tie = digest(f"tie|{seed}|{doc['id']}|{s['sid']}")
        out.append(
            {
                "sid": s["sid"],
                "tie": tie,
                "random": int(tie[:13], 16) / 16**13,
                "raw_confidence": 1 - v["conf"],
                "calibrated_error_risk": float(err[j]),
                "weighted_risk": float(err[j]) * weight(s["key"]),
                "uncertainty_boundary": -abs((1 - err[j]) - 0.5),
                "crop_ok": crop_ok,
                "crop": float(crop[j]),
                "review": float(review[j]),
                "predicted_net_benefit": float(review[j] - max(0, crop[j] if crop_ok else 0)),
            }
        )
    return out


def actions(points, method, cap=(1, 1)):
    if method == "keep_original":
        return []
    cr, rv = cap
    if method != "predicted_net_benefit":
        field = "predicted_net_benefit" if method == "benefit_review_first" else method
        ranked = sorted(points, key=lambda v: (-v[field], v["tie"]))
        rev = ranked[:1] if rv else []
        used = {v["sid"] for v in rev}
        crop = (
            next((v for v in ranked if v["crop_ok"] and v["sid"] not in used), None) if cr else None
        )
        return [("review", v["sid"]) for v in rev] + ([("crop", crop["sid"])] if crop else [])
    # Top two per action suffice when one crop and one review can be used on distinct slots.
    options = []
    for a, cap_ in [("review", rv), ("crop", cr)]:
        choices = [v for v in points if v[a] > 0 and (a != "crop" or v["crop_ok"])]
        choices.sort(key=lambda v: (-v[a], v["tie"]))
        options.append([None] + choices[:2] if cap_ else [None])
    best = (0.0, 0, "")
    pick = []
    for rev, crop in product(*options):
        if rev and crop and rev["sid"] == crop["sid"]:
            continue
        pair = [(a, v) for a, v in [("review", rev), ("crop", crop)] if v]
        key = (sum(v[a] for a, v in pair), -len(pair), "".join(v["tie"] for _, v in pair))
        if key > best:
            best = key
            pick = [(a, v["sid"]) for a, v in pair]
    return pick


def apply_actions(meta, doc, ss, pred, assignment, g):
    out = pred.copy()
    slot_by = {s["sid"]: s for s in ss}
    mapping = None
    events = []
    for a, sid in assignment:
        s = slot_by[sid]
        orig = out[sid]
        if a == "crop":
            out[sid], info = reread(doc, meta, s, orig)
        else:
            if mapping is None:
                mapping = row_mapping(doc, ss, g)
            answer = label_for(s, g, mapping)
            out[sid] = queried_value(orig, answer)
            info = {
                "state": "unresolved" if answer is None else answer["status"],
                "logical": 1,
                "physical": 0,
            }
        events.append({"action": a, "sid": sid, **info})
    return out, events


@lru_cache(maxsize=8)
def broker_frame(i):
    registry = read(STORE / "registry.json")
    if registry[i]["role"] != "acquisition":
        raise PermissionError("acquisition-only broker")
    d = load_document(i)
    ss = slots(d)
    g = read(STORE / "acquisition_vault" / f"{i}.json")
    return {s["sid"]: s for s in ss}, g, row_mapping(d, ss, g)


def ask(i, sid):
    by, g, mapping = broker_frame(i)
    return label_for(by[sid], g, mapping)


def acquire(metas, predictions, router, method, seed):
    queue = []
    per = {}
    answers = defaultdict(dict)
    ledger = []
    for meta in metas:
        i = meta["id"]
        doc = load_document(i)
        ss = slots(doc)
        pts = scores(doc, ss, predictions[i], router, seed)
        allowed = {s["sid"] for s in ss if s["anchor"] >= 0}
        per[i] = len(allowed)
        queue.extend((v[method], v["tie"], i, v["sid"]) for v in pts if v["sid"] in allowed)
    K = min(
        2 * sum(m > 0 for m in per.values()),
        sum(min(4, m) for m in per.values()),
        100 if metas[0]["corpus"] == AD else 96,
    )
    cap = min(len(queue), math.ceil(1.25 * K))
    for _, _, i, sid in sorted(queue, key=lambda x: (-x[0], x[1])):
        if len(ledger) >= cap or sum(map(len, answers.values())) >= K:
            break
        if len(answers[i]) >= 4:
            continue
        response = ask(i, sid)
        ledger.append(
            {"id": i, "sid": sid, "status": response["status"] if response else "unresolved"}
        )
        if response is not None:
            answers[i][sid] = response
    return dict(answers), ledger, K
