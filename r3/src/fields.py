"""Gold-independent action slots, train/evaluation broker, row scoring, and crop OCR."""

from __future__ import annotations
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import io, json, math, os, re, subprocess, time, unicodedata
from typing import Any
import numpy as np
from scipy.optimize import linear_sum_assignment
from data import AD, REG, ROW, IN, STORE, RES, read, write, norm, digest, pdf_for
from vrdu import match_utils
from ocr_identity import current_reader


@lru_cache(maxsize=2)
def schema(c):
    return read(IN / c / "meta.json")["entity_name_to_match_func"]


ALIASES = {
    "advertiser": ["advertiser", "client"],
    "agency": ["agency"],
    "contract_num": ["contract", "order", "invoice"],
    "flight_from": ["flight", "from", "start"],
    "flight_to": ["flight", "to", "end"],
    "gross_amount": ["gross", "total"],
    "product": ["product", "brand"],
    "tv_address": ["address", "station"],
    "property": ["station", "property", "market"],
    "file_date": ["received", "dated", "date"],
    "registration_num": ["registration", "number"],
    "registrant_name": ["registrant", "registrants"],
    "foreign_principle_name": ["principal", "foreign"],
    "signer_name": ["signature", "signed"],
    "signer_title": ["title", "position"],
}
XC = {
    "channel": 0.09,
    "program_desc": 0.27,
    "program_start_date": 0.43,
    "program_end_date": 0.55,
    "sub_amount": 0.87,
}
DATE = re.compile(r"(?<!\d)\d{1,4}[-/.]\d{1,2}(?:[-/.]\d{2,4})?(?!\d)")
PRICE = re.compile(r"(?:\$\s*\d|\d[\d,]*\.\d{2}\b)")


def box_union(boxes):
    if not boxes:
        return None
    return [
        min(a[0] for a in boxes),
        min(a[1] for a in boxes),
        max(a[2] for a in boxes),
        max(a[3] for a in boxes),
    ]


def center(b):
    return ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)


def weight(k):
    return 3 if k in {"contract_num", "gross_amount", "sub_amount", "registration_num"} else 1


def valid_value(k, s):
    t = norm(s)
    if not t:
        return False
    if k in {"contract_num", "registration_num"}:
        return bool(re.search(r"\d", t))
    if k in {"gross_amount", "sub_amount"}:
        return bool(re.search(r"\d", t))
    if k in {"flight_from", "flight_to", "file_date", "program_start_date", "program_end_date"}:
        return bool(re.search(r"\d", t))
    return True


def make_slot(k, p, anchor, row=-1):
    return {"sid": f"{row}:{k}", "key": k, "page": p, "anchor": anchor, "row": row}


def slots(doc):
    pages = doc["pages"]
    c = doc["corpus"]
    result = []
    rid = 0
    lookup = defaultdict(list)
    for p, words in enumerate(pages):
        for i, (s, b, _) in enumerate(words):
            lookup[re.sub("[^a-z]", "", norm(s))].append((p, i))
    for k in schema(c):
        if k in ROW:
            continue
        found = [x for a in ALIASES.get(k, []) for x in lookup[a]]
        if found:
            p, i = found[0]
        else:
            p, i = 0, 0 if pages and pages[0] else -1
        result.append(make_slot(k, p, i))
    if c != AD:
        return result
    for p, words in enumerate(pages):
        if not words:
            continue
        candidate = []
        for i, (s, b, _) in enumerate(words):
            x, y = center(b)
            if 170 < y < 960 and (DATE.search(s) or PRICE.search(s)):
                candidate.append((y, i))
        lines = []
        for y, i in sorted(candidate):
            if not lines or y - lines[-1][0] > 11:
                lines.append([y, [i]])
            else:
                lines[-1][1].append(i)
        xy = np.asarray([center(w[1]) for w in words])
        for y, ii in lines:
            near = np.flatnonzero(abs(xy[:, 1] - y) <= 13)
            if len(near) < 3:
                continue
            for k in ROW:
                j = min(near, key=lambda j: abs(xy[j, 0] / 1000 - XC[k]))
                result.append(make_slot(k, p, int(j), rid))
            rid += 1
    return result


def val(text="", box=None, page=0, words=None, p=0.0):
    return {
        "text": str(text),
        "box": box,
        "page": int(page),
        "words": list(words or []),
        "conf": float(p),
    }


def heuristic(doc, ss):
    out = {}
    for s in ss:
        k = s["key"]
        pg = s["page"]
        ww = doc["pages"][pg] if pg < len(doc["pages"]) else []
        a = s["anchor"]
        if a < 0 or not ww:
            out[s["sid"]] = val()
            continue
        ax, ay = center(ww[a][1])
        ids = []
        if s["row"] != -1:
            order = sorted(
                (abs(center(w[1])[0] - 1000 * XC[k]), j)
                for j, w in enumerate(ww)
                if abs(center(w[1])[1] - ay) <= 12 and valid_value(k, w[0])
            )
        else:
            order = sorted(
                (abs(center(w[1])[0] - ax) + 3 * abs(center(w[1])[1] - ay), j)
                for j, w in enumerate(ww)
                if j != a
                and center(w[1])[1] >= ay - 9
                and center(w[1])[1] <= ay + 110
                and (center(w[1])[0] > ax + 3 or center(w[1])[1] > ay + 7)
                and valid_value(k, w[0])
            )
        if order:
            idx = order[0][1]
            ids = [idx]
            b = ww[idx][1]
            out[s["sid"]] = val(ww[idx][0], b, pg, ids, 1 / (1 + order[0][0] / 45))
        else:
            out[s["sid"]] = val()
    return out


def row_mapping(doc, ss, gold):
    centers = {}
    for s in ss:
        if s["row"] >= 0 and s["anchor"] >= 0:
            p = s["page"]
            centers[s["row"]] = (p, center(doc["pages"][p][s["anchor"]][1])[1])
    gr = {}
    for j, r in enumerate(gold["rows"]):
        if r:
            p = next(iter(r.values()))["page"]
            ys = [center(x["box"])[1] * 1000 for x in r.values() if x["page"] == p]
            if ys:
                gr[j] = (p, float(np.median(ys)))
    eligible = {}
    for ix, (p, y) in centers.items():
        candidates = sorted(
            (abs(z - y), j) for j, (q, z) in gr.items() if q == p and abs(z - y) <= 22
        )
        if not candidates:
            eligible[ix] = -1
        elif len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 4:
            eligible[ix] = None
        else:
            eligible[ix] = candidates[0][1]
    # A purchased query cannot silently credit two candidates with the same gold row.
    for j in gr:
        same = [i for i, t in eligible.items() if t == j]
        if len(same) > 1:
            same.sort(key=lambda i: (abs(centers[i][1] - gr[j][1]), i))
            for i in same[1:]:
                eligible[i] = None
    return eligible


def label_for(slot, gold, mapping):
    k = slot["key"]
    row = slot["row"]
    if row < 0:
        values = gold["single"].get(k, [])
    elif mapping.get(row) is None:
        return None
    elif mapping[row] == -1:
        values = []
    else:
        u = gold["rows"][mapping[row]].get(k)
        values = [u] if u else []
    return {"status": "present" if values else "absent", "values": values}


def queried_value(orig, label):
    if label is None:
        return orig
    if not label["values"]:
        return val("", None, orig["page"], [], 1)
    x = label["values"][0]
    return val(x["text"].strip(), [round(1000 * q) for q in x["box"]], x["page"], x["words"], 1)


@lru_cache(maxsize=35000)
def type_match(kind, pred, truth):
    if not pred or not truth:
        return False
    klass = getattr(match_utils, kind, match_utils.DefaultMatch)
    # VRDU type matchers operate on strings. No predicted answer or label is completed by the evaluator.
    try:
        return bool(klass.match((pred, None, []), [(t, None, []) for t in truth]))
    except (ValueError, TypeError, IndexError, OverflowError):
        return norm(pred) in {norm(t) for t in truth}


def match(k, pred, vs, c):
    return type_match(schema(c).get(k, "DefaultMatch"), pred, tuple(x["text"] for x in vs))


def doc_score(doc, ss, pred, gold, *, detailed=False):
    c = doc["corpus"]
    edits = defaultdict(int)
    rows = defaultdict(dict)
    scalar = {}
    g = gold["single"]
    mass = 0
    err = 0
    exact = 0
    available = 0
    per_key = defaultdict(lambda: defaultdict(int))
    uniform_scalar = 0
    for s in ss:
        x = pred.get(s["sid"], {})
        txt = x.get("text", "").strip()
        if not txt:
            continue
        if s["row"] < 0:
            scalar[s["key"]] = txt
        else:
            rows[s["row"]][s["key"]] = txt
    for k in set(g) | set(scalar):
        vs = g.get(k, [])
        txt = scalar.get(k, "")
        if detailed:
            per_key[k]["gold"] += int(bool(vs))
            per_key[k]["predicted"] += int(bool(txt))
            per_key[k]["exact"] += int(
                bool(txt and vs) and norm(txt) in {norm(x["text"]) for x in vs}
            )
        if vs:
            mass += weight(k)
            available += 1
            exact += int(bool(txt) and norm(txt) in {norm(x["text"]) for x in vs})
        if bool(vs) != bool(txt) or (vs and not match(k, txt, vs, c)):
            err += weight(k)
            kind = "extra" if not vs else "omission" if not txt else "substitution"
            edits[kind] += 1
            edits["weighted_" + kind] += weight(k)
            if detailed:
                per_key[k][kind] += 1
                uniform_scalar += 1
    gr = gold["rows"]
    pr = list(rows.values())
    ng, np_ = len(gr), len(pr)
    perfect = 0
    for r in gr:
        mass += sum(weight(k) for k in r)
        available += len(r)
    # Fixed weighted edit cost with one-to-one complete-row matching, including dummies for missing/extra rows.
    n = max(ng, np_)
    uniform_row = 0
    if n:
        M = np.zeros((n, n), dtype=float)
        unweighted = np.zeros((n, n), dtype=np.int32) if detailed else None
        ex = np.zeros((n, n), dtype=int)
        for a in range(n):
            gt = gr[a] if a < ng else {}
            for b in range(n):
                pt = pr[b] if b < np_ else {}
                for k in set(gt) | set(pt):
                    if k not in gt or k not in pt or not match(k, pt[k], [gt[k]], c):
                        M[a, b] += weight(k)
                        if detailed:
                            unweighted[a, b] += 1
                    if k in gt and k in pt and norm(pt[k]) == norm(gt[k]["text"]):
                        ex[a, b] += 1
        ii, jj = linear_sum_assignment(M)
        if detailed:
            ui, uj = linear_sum_assignment(unweighted)
            uniform_row = int(unweighted[ui, uj].sum())
        err += int(M[ii, jj].sum())
        exact += int(ex[ii, jj].sum())
        perfect = sum(i < ng and j < np_ and M[i, j] == 0 for i, j in zip(ii, jj))
        for a, b in zip(ii, jj):
            gt = gr[a] if a < ng else {}
            pt = pr[b] if b < np_ else {}
            for k in set(gt) | set(pt):
                if detailed:
                    per_key[k]["gold"] += int(k in gt)
                    per_key[k]["predicted"] += int(k in pt)
                    per_key[k]["exact"] += int(
                        k in gt and k in pt and norm(pt[k]) == norm(gt[k]["text"])
                    )
                if k in gt and k in pt and match(k, pt[k], [gt[k]], c):
                    continue
                kind = "extra" if k not in gt else "omission" if k not in pt else "substitution"
                edits[kind] += 1
                edits["weighted_" + kind] += weight(k)
                if detailed:
                    per_key[k][kind] += 1
    assert err == sum(edits.get("weighted_" + q, 0) for q in ["extra", "omission", "substitution"])
    result = {
        "loss": float(err / max(1, mass)),
        "weighted_errors": int(err),
        "edit_counts": dict(edits),
        "gold_mass": int(mass),
        "exact": int(exact),
        "gold_cells": int(available),
        "perfect_rows": int(perfect),
        "row_den": n,
        "gold_rows": ng,
        "pred_rows": np_,
    }
    if detailed:
        result["uniform_loss"] = (uniform_scalar + uniform_row) / max(1, available)
        result["per_key"] = {k: dict(v) for k, v in per_key.items()}
    return result


def roi_for(doc, slot, orig):
    p = orig["page"] if orig.get("box") else slot["page"]
    words = doc["pages"][p] if p < len(doc["pages"]) else []
    if not words:
        return None
    b = orig.get("box")
    if b is None:
        if slot["anchor"] < 0:
            return None
        x, y, X, Y = words[slot["anchor"]][1]
        b = [max(0, x - 2), max(0, y - 3), min(1000, X + 110), min(1000, Y + 20)]
    return (
        int(p),
        tuple([max(0, b[0] - 4), max(0, b[1] - 3), min(1000, b[2] + 4), min(1000, b[3] + 3)]),
    )


@lru_cache(maxsize=3)
def rendering(pdf, p):
    import fitz
    from PIL import Image

    with fitz.open(pdf) as f:
        pix = f[p].get_pixmap(matrix=fitz.Matrix(2, 2), colorspace=fitz.csGRAY, alpha=False)
        image = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    fitz.TOOLS.store_shrink(100)
    return image


def reread(doc, meta, slot, orig):
    roi = roi_for(doc, slot, orig)
    if roi is None:
        return orig, {"state": "infeasible", "physical": 0, "logical": 0, "seconds": 0.0}
    p, b = roi
    signature = digest(str((meta["pdf_sha256"], p, b, "tesseract-eng-psm6-dpi144-v1")))
    reader = current_reader()
    tgt = (
        Path(os.environ.get("DF_RERUN_ROOT", STORE / "reruns"))
        / reader["tag"]
        / signature[:2]
        / (signature + ".json")
    )
    if tgt.is_file():
        r = read(tgt)
        physical = 0
    else:
        t = time.perf_counter()
        physical = 1
        try:
            image = rendering(str(pdf_for(meta["corpus"], meta["name"])), p)
            crop = image.crop(
                tuple(
                    int(a * w / 1000)
                    for a, w in zip(b, (image.width, image.height, image.width, image.height))
                )
            )
            stream = io.BytesIO()
            crop.save(stream, format="PNG")
            run = subprocess.run(
                [
                    os.environ.get("DF_TESSERACT", "tesseract"),
                    "stdin",
                    "stdout",
                    "-l",
                    "eng",
                    "--psm",
                    "6",
                ],
                input=stream.getvalue(),
                capture_output=True,
                timeout=8,
                env={**os.environ, "OMP_THREAD_LIMIT": "1"},
            )
            txt = run.stdout.decode(errors="replace").strip() if run.returncode == 0 else ""
            r = {
                "raw": txt,
                "state": "ok" if run.returncode == 0 else "failed",
                "seconds": time.perf_counter() - t,
            }
        except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
            r = {
                "raw": "",
                "state": "failed",
                "error": type(exc).__name__,
                "seconds": time.perf_counter() - t,
            }
        write(tgt, r)
    new = (
        val(r["raw"], list(b), p, orig["words"] if p == orig["page"] else [], orig["conf"])
        if valid_value(slot["key"], r["raw"])
        else orig
    )
    return new, {
        "state": r["state"],
        "physical": physical,
        "logical": 1,
        "seconds": r["seconds"],
        "cache_id": signature,
        "reader_tag": reader["tag"],
    }
