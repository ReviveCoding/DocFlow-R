"""Paired cluster intervals for a released study ledger. No experiment data are bundled."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PRIMARY = {"AD_CELLS":"loss", "REG_NAMES":"micro_f1", "AD_ROWS":"loss", "AD_LABELS":"loss"}
TRAINING_SEEDS = {"17", "41", "73"}
COUNTS = ("tp", "fp", "fn")


def effect(totals, metric):
    if metric == "loss":
        return totals[..., 0] / totals[..., 1]
    a = totals[..., :3]
    b = totals[..., 3:]
    def f1(x):
        den = 2 * x[..., 0] + x[..., 1] + x[..., 2]
        return np.divide(2 * x[..., 0], den, out=np.full(den.shape, np.nan), where=den != 0)
    return f1(b) - f1(a)


def paired_summary(rows, contrast, expected):
    metric = PRIMARY[contrast]
    docs = defaultdict(dict)
    cluster_of = {}
    for row in rows:
        if row["contrast"] != contrast:
            continue
        i, group, seed = (row[k].strip() for k in ("document_id","cluster_id","seed"))
        if not i or not group or cluster_of.setdefault(i, group) != group or seed in docs[i]:
            raise ValueError("Invalid group, missing ID or duplicate document/seed record")
        if metric == "loss":
            control, method = (float(row[p + "_loss"]) for p in ("control", "method"))
            if not np.isfinite([control, method]).all() or min(control, method) < 0:
                raise ValueError("Loss must be nonnegative and finite")
            docs[i][seed] = np.array([method-control, 1.0])
        else:
            values = [int(row[p + "_" + k]) for p in ("control", "method") for k in COUNTS]
            for tp, fp, fn in (values[:3], values[3:]):
                if min(tp, fp, fn) < 0 or tp + fp > 1 or tp + fn > 1:
                    raise ValueError("Invalid one-field confusion counts")
            if values[0]+values[2] != values[3]+values[5]:
                raise ValueError("Arms disagree on field presence")
            docs[i][seed] = np.array(values,dtype=float)
    if not docs:
        raise ValueError("No rows for contrast")
    if cluster_of != expected:
        raise ValueError("Document coverage or group differs from frozen evaluation cohort")
    required = TRAINING_SEEDS if metric=="loss" else {"fixed"}
    groups = defaultdict(list)
    for i in sorted(docs):
        if docs[i].keys() != required:
            raise ValueError(f"Incomplete or unexpected seeds for {i}")
        groups[cluster_of[i]].append(np.mean([docs[i][s] for s in sorted(required)], axis=0))
    matrix = np.stack([np.sum(groups[k], axis=0) for k in sorted(groups)])
    point = float(effect(matrix.sum(axis=0), metric))
    out = {"contrast":contrast,"metric":metric,"documents":len(docs),"clusters":len(groups),
           "delta_method_minus_control":point if np.isfinite(point) else None,
           "minimum_30_groups_met":len(groups)>=30,"draws":0,"adjusted_98_75":None}
    if len(groups) < 2 or not np.isfinite(point):
        return out
    rng = np.random.default_rng(20261122)
    draws = []
    block = min(256, max(1, 100000 // len(groups)))
    for start in range(0, 20000, block):
        indices = rng.integers(0, len(groups), size=(min(block,20000-start),len(groups)))
        draws.append(effect(matrix[indices].sum(axis=1),metric))
    draws = np.concatenate(draws)
    out.update(draws=len(draws),undefined_draws=int((~np.isfinite(draws)).sum()))
    if not out["undefined_draws"]:
        out["adjusted_98_75"] = np.quantile(draws,[.00625,.99375]).tolist()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger",type=Path)
    parser.add_argument("contrast",choices=PRIMARY)
    parser.add_argument("--cohort",type=Path,required=True,help="Frozen document_id,cluster_id CSV for this contrast")
    args = parser.parse_args()
    with args.cohort.open(encoding="utf-8",newline="") as stream:
        expected = {}
        for row in csv.DictReader(stream):
            i, cluster = row["document_id"].strip(), row["cluster_id"].strip()
            if not i or not cluster or i in expected:
                raise ValueError("Invalid or duplicate frozen cohort ID")
            expected[i] = cluster
    with args.ledger.open(encoding="utf-8",newline="") as stream:
        result = paired_summary(csv.DictReader(stream),args.contrast,expected)
    print(json.dumps(result,allow_nan=False,indent=2))


if __name__ == "__main__":
    main()
