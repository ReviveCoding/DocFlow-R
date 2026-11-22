from data import *
from pathlib import Path
import datetime, platform, statistics, torch, transformers, subprocess


def main():
    from reader_provenance import main as verify_reader

    verify_reader()
    dev = os.environ.get("DF_DEVICE", "cuda")
    pil = read(RES / "fits" / f"{AD}-17-pilot-{dev}.json")
    assert pil["optimizer_updates"] == 16 and len(pil["train_documents"]) <= 8
    a = read(RES / "representation_audit.json")
    rows = a["by_document"]
    reg = read(STORE / "registry.json")
    windows = {
        c: {
            role: sum(
                q["windows"] for q in rows if q["role"] == role and reg[q["id"]]["corpus"] == c
            )
            for role in ("fit", "acquisition", "refresh", "calibration", "dev")
        }
        for c in (AD, REG)
    }
    v0 = sum(3 * w["fit"] * 3 for w in windows.values())
    oof = sum(6 * w["fit"] for w in windows.values())
    updated = (
        6 * (windows[AD]["fit"] + windows[AD]["acquisition"]) * 6
        + 6 * (windows[REG]["fit"] + windows[REG]["acquisition"]) * 2
    )
    panel_times = []
    for q in (STORE / "reruns").rglob("*.json"):
        t = read(q).get("seconds")
        panel_times.append(t) if t is not None else None
    ctr = read(RES / "preoutcome_controls.json")
    reg_receipts = read(RES / "source_audit.json")
    with (IN / "layoutlmv3-base" / "model.safetensors").open("rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest() == ctr["model_sha256"]["model.safetensors"]
        )
    extra = {"pilot_crop_seconds_median": statistics.median(panel_times) if panel_times else None}
    if not panel_times:
        from fields import slots, heuristic, reread

        for i in pil["train_documents"]:
            d = load_document(i)
            ss = slots(d)
            rr = heuristic(d, ss)
            if ss:
                _, event = reread(d, reg[i], ss[0], rr[ss[0]["sid"]])
                panel_times.append(event["seconds"])
        extra["pilot_crop_seconds_median"] = statistics.median(panel_times) if panel_times else None
    budget = (
        read(BASE / "protocol" / "DocFlow_R_Experiment_Protocol_v1_1.json")
        if (BASE / "protocol").is_dir()
        else None
    )
    out = {
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "evidence": "train-only; no final vault access",
        "pilot": pil,
        "crop_reader": read(RES / "reader_provenance.json"),
        "logical_fit_count": 36,
        "windows": windows,
        "planned_core_training_forwards": v0 + oof + updated,
        "projected_training_hours_from_single_window": (v0 + oof + updated)
        * pil["seconds"]
        / pil["optimizer_updates"]
        / 3600,
        "hard_wall_clock_ceiling_hours": None,
        "runtime_policy": "one local GPU when idle; no paid units; finish all matched jobs; projected time is not a wallet allocation",
        "max_per_doc_physical_crop_and_review_per_arm": [1, 1],
        "K": ctr["K_per_arm"],
        "N": {k: v["strict_eligible"] for k, v in ctr["roster"].items()},
        "device": torch.cuda.get_device_name() if dev == "cuda" else platform.processor(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "input_hashes": reg_receipts,
        "template_uncertainty_reported": True,
        "timed_human_minutes": None,
        **extra,
    }
    write(RES / "resource_receipt.json", out)
    print(
        out["device"],
        out["planned_core_training_forwards"],
        out["projected_training_hours_from_single_window"],
    )


if __name__ == "__main__":
    main()
