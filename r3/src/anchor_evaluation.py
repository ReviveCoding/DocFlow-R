"""Evaluate the protocol's inexpensive schema-anchor comparator on development documents."""

from data import *
from fields import *
from collections import Counter
import statistics, time


def outcomes(doc, ss, pred, gold, mp):
    out = {}
    for s in ss:
        lbl = label_for(s, gold, mp)
        if lbl is not None:
            t = pred[s["sid"]]["text"]
            out[s["sid"]] = int(
                (not t and lbl["status"] == "absent")
                or match(s["key"], t, lbl["values"], doc["corpus"])
            )
    return out


def main():
    reg = read(STORE / "registry.json")
    totals = {}
    docs = []
    for c in (AD, REG):
        for role in ("fit", "dev"):
            vals = []
            for m in reg.values():
                if (m["corpus"], m["role"]) != (c, role):
                    continue
                i = m["id"]
                existing = STORE / "anchor_evaluation" / f"{i}.json"
                if existing.is_file():
                    rec = read(existing)
                    docs.append(rec)
                    vals.append(rec)
                    continue
                st = time.perf_counter()
                d = load_document(i)
                g = load_labels(i, role)
                ss = slots(d)
                pred = heuristic(d, ss)
                sc = doc_score(d, ss, pred, g)
                mp = row_mapping(d, ss, g)
                examples = sorted(ss, key=lambda s: (pred[s["sid"]]["conf"], digest(i + s["sid"])))
                selected = []
                for band in np.array_split(np.arange(len(examples)), 3):
                    ii = sorted(
                        band.tolist(),
                        key=lambda j: digest("anchor-panel|" + i + "|" + examples[j]["sid"]),
                    )[:2]
                    selected.extend(examples[j] for j in ii)
                panel = []
                for slot in selected if role == "fit" else []:
                    sid = slot["sid"]
                    base = pred[sid]
                    after, info = reread(d, m, slot, base)
                    pred[sid] = after
                    crop = (
                        doc_score(d, ss, pred, g)["loss"]
                        if after["text"] != base["text"]
                        else sc["loss"]
                    )
                    lbl = label_for(slot, g, mp)
                    pred[sid] = queried_value(base, lbl)
                    review = (
                        doc_score(d, ss, pred, g)["loss"]
                        if pred[sid]["text"] != base["text"]
                        else sc["loss"]
                    )
                    pred[sid] = base
                    panel.append(
                        {
                            "sid": sid,
                            "crop": info,
                            "crop_gain": sc["loss"] - crop,
                            "review_gain": sc["loss"] - review,
                            "resolved": lbl is not None,
                        }
                    )
                rec = dict(
                    corpus=c,
                    role=role,
                    id=i,
                    score=sc,
                    seconds=time.perf_counter() - st,
                    panel=panel,
                )
                docs.append(rec)
                vals.append(rec)
                write(STORE / "anchor_evaluation" / f"{i}.json", rec)
            mass = sum(x["score"]["gold_cells"] for x in vals)
            pp = [p for x in vals for p in x["panel"]]
            totals[c + "/" + role] = {
                "documents": len(vals),
                "mean_document_loss": statistics.mean(x["score"]["loss"] for x in vals),
                "strict_matching_cells": sum(x["score"]["exact"] for x in vals),
                "gold_cells": mass,
                "sampled_slots": len(pp),
                "logical_crops": sum(x["crop"]["logical"] for x in pp),
                "physical_crops_this_run": sum(x["crop"]["physical"] for x in pp),
                "crop_effects_gain_harm_unchanged": dict(
                    Counter(
                        "gain"
                        if x["crop_gain"] > 0
                        else "harm"
                        if x["crop_gain"] < 0
                        else "unchanged"
                        for x in pp
                    )
                ),
                "review_resolved": sum(x["resolved"] for x in pp),
            }
            print(c, role, totals[c + "/" + role], flush=True)
            write(RES / "anchor_evaluation_progress.json", totals)
    write(
        RES / "anchor_evaluation.json",
        {
            "method": "fixed OCR, geometry and schema anchor",
            "summary": totals,
            "documents": docs,
            "status": "complete; development diagnostic",
            "final_access": False,
        },
    )


if __name__ == "__main__":
    main()
