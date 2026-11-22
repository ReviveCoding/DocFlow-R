"""Paired, fresh-process replay of fixed-OCR schema-anchor extraction on the full development roster."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import argparse, cProfile, hashlib, io, json, math, os, pstats, subprocess, sys, time
import numpy as np
from data import *
from fields import XC, center, heuristic, slots, val, valid_value


def faster(d, ss):
    ret = {}
    page_xy = []
    valid = {}
    for j, ww in enumerate(d["pages"]):
        page_xy.append(np.asarray([center(w[1]) for w in ww], dtype=float).reshape(-1, 2))
    for s in ss:
        k = s["key"]
        j = s["page"]
        a = s["anchor"]
        ww = d["pages"][j]
        if a < 0 or not ww:
            ret[s["sid"]] = val()
            continue
        xy = page_xy[j]
        x, y = xy.T
        ax, ay = xy[a]
        if (j, k) not in valid:
            valid[j, k] = np.fromiter((valid_value(k, w[0]) for w in ww), dtype=bool, count=len(ww))
        valid_k = valid[j, k]
        if s["row"] >= 0:
            filt = valid_k & (abs(y - ay) <= 12)
            dist = abs(x - 1000 * XC[k])
        else:
            filt = valid_k & (y >= ay - 9) & (y <= ay + 110) & ((x > ax + 3) | (y > ay + 7))
            filt[a] = False
            dist = abs(x - ax) + 3 * abs(y - ay)
        ii = np.flatnonzero(filt)
        if len(ii):
            q = int(ii[np.argmin(dist[ii])])
            ret[s["sid"]] = val(ww[q][0], ww[q][1], j, [q], float(1 / (1 + dist[q] / 45)))
        else:
            ret[s["sid"]] = val()
    return ret


def roster():
    r = read(STORE / "registry.json")
    return sorted(
        (i for i, v in r.items() if v["role"] == "dev"), key=lambda i: digest("profiling" + i)
    )


def one(i, fast):
    d = load_document(i)
    ss = slots(d)
    return (faster if fast else heuristic)(d, ss)


def measure(fast):
    which = roster()
    dur = []
    sig = []
    t = time.perf_counter()
    one(which[0], fast)
    cold = time.perf_counter() - t
    for i in which[:3]:
        one(i, fast)
    for i in which:
        t = time.perf_counter()
        p = one(i, fast)
        dur.append(time.perf_counter() - t)
        sig.append(digest(json.dumps(p, sort_keys=True, separators=(",", ":"))))
    return {
        "cold_s": cold,
        "latencies_s": dur,
        "hashes": sig,
        "roster": which,
        "wall_warm_s": sum(dur),
        "warm_p50": float(np.quantile(dur, 0.5)),
        "warm_p95": float(np.quantile(dur, 0.95)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--child", choices=["fast", "base"])
    a = p.parse_args()
    if a.child:
        print(json.dumps(measure(a.child == "fast")))
        return
    folder = RES / "anchor_profile"
    folder.mkdir(exist_ok=True, parents=True)
    # Establish the bottleneck on a train-fit input; neither the held-out roster nor its labels select the optimization.
    reg = read(STORE / "registry.json")
    i = next(i for i, v in reg.items() if v["role"] == "fit" and v["corpus"] == AD)
    trace = cProfile.Profile()
    trace.runcall(one, i, False)
    stream = io.StringIO()
    pstats.Stats(trace, stream=stream).sort_stats("cumtime").print_stats(14)
    (folder / "train_profile.txt").write_text(stream.getvalue())
    for b in range(10):
        for name in ["base", "fast"] if b % 2 == 0 else ["fast", "base"]:
            path = folder / f"{b}-{name}.json"
            if not path.exists():
                val_ = subprocess.run(
                    [sys.executable, __file__, "--child", name],
                    check=True,
                    text=True,
                    capture_output=True,
                )
                write(path, json.loads(val_.stdout))
    base = [read(folder / f"{b}-base.json") for b in range(10)]
    fast = [read(folder / f"{b}-fast.json") for b in range(10)]
    assert all(
        x["roster"] == y["roster"] and x["hashes"] == y["hashes"] for x, y in zip(base, fast)
    )
    records = {}
    for key in ["cold_s", "warm_p50", "warm_p95", "wall_warm_s"]:
        a = np.array([r[key] for r in base])
        b = np.array([r[key] for r in fast])
        rng = np.random.default_rng(20261121)
        pick = rng.integers(0, 10, size=(20000, 10))
        effect = 1 - b[pick].mean(axis=1) / a[pick].mean(axis=1)
        records[key] = {
            "baseline_s": float(a.mean()),
            "optimized_s": float(b.mean()),
            "relative_reduction": float(1 - b.mean() / a.mean()),
            "paired_95": np.quantile(effect, [0.025, 0.975]).tolist(),
        }
    write(
        RES / "anchor_profile_results.json",
        {
            "scope": "local CPU, archived fixed OCR to schema-anchor fields; no neural inference, network, review, or fresh full-page OCR",
            "paired_blocks": 10,
            "warm_documents_per_path_per_block": len(base[0]["roster"]),
            "all_output_and_confidence_hashes_equal": True,
            "measurements": records,
            "meets_10pct_rule": records["warm_p95"]["relative_reduction"] >= 0.1
            and records["warm_p95"]["paired_95"][0] > 0,
        },
    )


if __name__ == "__main__":
    main()
