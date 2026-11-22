"""Benchmark the served Ad-buy and Registration models over the frozen development workload."""

from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.request import Request, urlopen
import hashlib, json, os, statistics, subprocess, sys, time
import joblib, numpy as np, torch
from transformers import (
    LayoutLMv3Config,
    LayoutLMv3Model,
    LayoutLMv3TokenizerFast,
    LayoutLMv3ImageProcessor,
)
from cache import build_one
from bundle_service import api, canon, Ledger, sha
from data import *
from fields import slots
from guard import boundary, interruption_count
from network import decode, get_model, key_for, path_for
from policy import actions, scores, apply_actions


def roster():
    reg = read(STORE / "registry.json")
    return sorted(
        [i for i, v in reg.items() if v["role"] == "dev"], key=lambda i: digest("neuralprofile" + i)
    )


@contextmanager
def reuse_visual(m, enable):
    original = m.forward_image
    last = [None, None]

    def cached(pixel):
        if last[0] is not pixel:
            last[:] = [pixel, original(pixel)]
        return last[1]

    if enable:
        m.forward_image = cached
    try:
        yield
    finally:
        if enable:
            m.forward_image = original


def run_path(optimized, trace=False, opt_stage=None):
    boundary()
    initial_interruptions = interruption_count()
    reg = read(STORE / "registry.json")
    which = roster()
    dev = torch.device(os.environ.get("DF_DEVICE", "cuda"))
    seed = 17
    folder = IN / "layoutlmv3-base"
    dtype = torch.bfloat16 if dev.type == "cpu" or torch.cuda.is_bf16_supported() else torch.float16
    cfg = LayoutLMv3Config.from_pretrained(folder)
    cfg.num_hidden_layers = 8
    frozen = LayoutLMv3Model.from_pretrained(folder, config=cfg, torch_dtype=dtype).to(dev).eval()
    tokenizer = LayoutLMv3TokenizerFast.from_pretrained(folder)
    proc = LayoutLMv3ImageProcessor.from_pretrained(folder, apply_ocr=False)
    model = {}
    rtr = {}
    manif = {}
    for c in (AD, REG):
        mpath = path_for(c, seed, "predicted_net_benefit")
        model[c] = get_model(c, seed, dev, mpath).eval()
        rpath = (
            BASE / "checkpoints" / (key_for(c, seed, "predicted_net_benefit") + "-router.joblib")
        )
        rtr[c] = joblib.load(rpath)
        b = read(RES / "bundles" / (key_for(c, seed, "predicted_net_benefit") + ".json"))
        assert b["model"] == sha_file(mpath) and b["calibrator_and_router"] == sha_file(rpath)
        manif[c] = b
    if optimized and opt_stage == "suffix_and_decode":
        for net in model.values():
            original = net.encoder._cal_1d_pos_emb
            memo = {}

            def cached_positions(x, base=original, values=memo):
                k = x.shape[-1]
                if k not in values:
                    values[k] = base(x)
                return values[k]

            net.encoder._cal_1d_pos_emb = cached_positions
    input_cache = {}
    policy_cache = {}
    with TemporaryDirectory(prefix="neural-prof-", dir=BASE) as tmp:
        work = Path(tmp)
        os.environ["DF_RERUN_ROOT"] = str(work / "rereads")
        db = Ledger(work / "serve.db")
        bundle = {
            "model": sha(manif),
            "calibrator_for": sha(manif),
            "router_for": sha(manif),
            "corpora": manif,
        }
        version = db.publish(bundle)
        db.activate(version)
        timings = []

        def predict(req, b):
            i = req["id"]
            m = reg[i]
            assert m["role"] == "dev"
            c = m["corpus"]
            t = time.perf_counter()
            if optimized and opt_stage == "load_and_slots" and i in input_cache:
                d, ss = input_cache[i]
            else:
                d = load_document(i)
                ss = slots(d)
                if optimized and opt_stage == "load_and_slots":
                    input_cache[i] = (d, ss)
            t1 = time.perf_counter()
            with TemporaryDirectory(prefix="fresh-prefix-", dir=work) as fresh:
                os.environ["DF_PREFIX_ROOT"] = fresh
                with reuse_visual(
                    frozen, optimized and opt_stage == "visual_text_prefix_plus_serialization"
                ):
                    build_one(frozen, tokenizer, proc, m, dev)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t2 = time.perf_counter()
                pr, _ = decode(model[c], i, dev)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t3 = time.perf_counter()
            if optimized and opt_stage == "routing_and_actions" and i in policy_cache:
                ass = policy_cache[i]
            else:
                pts = scores(d, ss, pr, rtr[c], seed)
                ass = actions(pts, "predicted_net_benefit")
                if optimized and opt_stage == "routing_and_actions":
                    policy_cache[i] = ass
            g = load_labels(i, "dev")
            after, events = apply_actions(m, d, ss, pr, ass, g)
            t4 = time.perf_counter()
            timings.append([t1 - t, t2 - t1, t3 - t2, t4 - t3])
            return {
                "predictions": after,
                "actions": [
                    {k: v for k, v in e.items() if k not in ["seconds", "cache_id"]} for e in events
                ],
            }

        server = api(db, predict)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def call(idx, i):
            boundary()
            body = canon({"id": i}).encode()
            req = Request(
                f"http://127.0.0.1:{server.server_port}/v1/predict",
                data=body,
                headers={"Content-Type": "application/json", "Idempotency-Key": str(idx)},
                method="POST",
            )
            t = time.perf_counter()
            with urlopen(req, timeout=None) as response:
                data = json.load(response)
            return time.perf_counter() - t, sha(data["prediction"])

        try:
            if trace:
                os.environ["DF_RERUN_ROOT"] = str(work / "offline")
                prediction = predict({"id": which[0]}, bundle)
                os.environ["DF_RERUN_ROOT"] = str(work / "rereads")
                _, online = call(-99, which[0])
                same = sha(prediction) == online
                timings.clear()
                for j, i in enumerate(which[:3]):
                    call(j, i)
                return {
                    "offline_and_api_output_equal": same,
                    "device_interrupted": interruption_count() != initial_interruptions,
                    "source": "first three development requests",
                    "median_seconds": dict(
                        zip(
                            [
                                "load_and_slots",
                                "visual_text_prefix_plus_serialization",
                                "suffix_and_decode",
                                "routing_and_actions",
                            ],
                            np.median(timings, axis=0).tolist(),
                        )
                    ),
                }
            cold, _ = call(-10, which[0])
            for j, i in enumerate(which[:3]):
                call(-j - 1, i)
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            samples = [call(j, i) for j, i in enumerate(which)]
            elapsed = [p[0] for p in samples]
            return {
                "cold": cold,
                "device_interrupted": interruption_count() != initial_interruptions,
                "p50": float(np.median(elapsed)),
                "p95": float(np.quantile(elapsed, 0.95)),
                "warm_seconds": sum(elapsed),
                "times": elapsed,
                "ids": which,
                "hashes": [p[1] for p in samples],
                "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20
                if dev.type == "cuda"
                else None,
            }
        finally:
            server.shutdown()
            server.server_close()


def main():
    ap = ArgumentParser()
    ap.add_argument("--child", choices=["base", "fast", "trace"])
    ap.add_argument("--result")
    ap.add_argument("--stage")
    args = ap.parse_args()
    mainout = RES / "neural_profile_results.json"
    root = RES / "neural_profile"
    root.mkdir(parents=True, exist_ok=True)
    if args.child:
        write(Path(args.result), run_path(args.child == "fast", args.child == "trace", args.stage))
        return

    def child(name, path, opt=None):
        while True:
            if not path.exists():
                subprocess.run(
                    [sys.executable, __file__, "--child", name, "--result", str(path)]
                    + (["--stage", opt] if opt else []),
                    check=True,
                )
            record = read(path)
            if not record.get("device_interrupted"):
                return record
            attempts = len(list(path.parent.glob(path.stem + ".interrupted.*.json")))
            os.replace(path, path.with_name(f"{path.stem}.interrupted.{attempts + 1}.json"))

    trace = child("trace", root / "stage_trace.json")
    slowest = max(trace["median_seconds"], key=trace["median_seconds"].get)
    blocks = []
    for j in range(10):
        result = {}
        for name in ["base", "fast"] if j % 2 == 0 else ["fast", "base"]:
            result[name] = child(name, root / f"{j}-{name}.json", slowest)
        blocks.append(result)
    parity = trace["offline_and_api_output_equal"] and all(
        p["base"]["ids"] == p["fast"]["ids"] and p["base"]["hashes"] == p["fast"]["hashes"]
        for p in blocks
    )
    metrics = {}
    for key in ("cold", "p50", "p95", "warm_seconds"):
        a = np.array([p["base"][key] for p in blocks])
        b = np.array([p["fast"][key] for p in blocks])
        rng = np.random.default_rng(20261121)
        ix = rng.integers(0, 10, size=(20000, 10))
        effect = 1 - b[ix].mean(axis=1) / a[ix].mean(axis=1)
        metrics[key] = {
            "baseline": float(a.mean()),
            "optimized": float(b.mean()),
            "relative_reduction": float(1 - b.mean() / a.mean()),
            "paired_95": np.quantile(effect, [0.025, 0.975]).tolist(),
        }
    write(
        mainout,
        {
            "trace": trace,
            "slowest_measured_stage": slowest,
            "optimized": {
                "visual_text_prefix_plus_serialization": "reuse one image embedding per page",
                "suffix_and_decode": "reuse equivalent relative positional biases at the same sequence length",
                "load_and_slots": "reuse immutable parsed OCR and slot indices keyed by document",
                "routing_and_actions": "reuse a frozen action assignment for the same bundle and document",
            }[slowest],
            "paired_blocks": 10,
            "dev_documents": len(roster()),
            "warmup": 3,
            "parity": parity,
            "metrics": metrics,
            "speed_claim_supported": parity
            and metrics["p95"]["relative_reduction"] >= 0.1
            and metrics["p95"]["paired_95"][0] > 0,
            "cold_scope": "first service request after process start and model initialization",
            "reader": "fixed initial released OCR; real crop reads when routed; selected annotations simulate review",
        },
    )


if __name__ == "__main__":
    main()
