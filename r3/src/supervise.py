"""Persistent experiment sequencing with durable receipts, early CPU work and a shared GPU admission check."""

from pathlib import Path
import argparse, datetime, json, os, shutil, subprocess, sys, time, traceback
from guard import device

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "src"
R = ROOT / "results"
T = ROOT / "store"
L = ROOT / "logs"
for folder in (R, T, L):
    folder.mkdir(exist_ok=True, parents=True)


def put(path, x):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(x, ensure_ascii=False), encoding="utf8")
    os.replace(tmp, path)


def status(state, **kw):
    put(
        R / "worker_status.json",
        {
            "state": state,
            "time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "pid": os.getpid(),
            **kw,
        },
    )


def lock():
    f = (ROOT / "worker.lock").open("a+b")
    if not f.tell():
        f.write(b"0")
        f.flush()
    f.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return f


def python_ready():
    bins = (
        [
            (ROOT / "runtime/Scripts/python.exe", L / "runtime-ready.txt"),
            (ROOT / "venv/Scripts/python.exe", L / "install-other.txt"),
        ]
        if os.name == "nt"
        else [(Path(sys.executable), None)]
    )
    for p, receipt in bins:
        if p.exists() and (receipt is None or (receipt.exists() and receipt.stat().st_size)):
            out = subprocess.run(
                [
                    str(p),
                    "-c",
                    "import numpy,sklearn,torch,transformers,fitz,editdistance; from transformers import LayoutLMv3Model; print(str(torch.__version__),transformers.__version__)",
                ],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=600,
            )
            if not out.returncode:
                if (R / "resource_receipt.json").is_file():
                    expected = json.loads((R / "resource_receipt.json").read_text(encoding="utf8"))
                    if out.stdout.strip().splitlines()[-1].split() != [
                        expected["torch"],
                        expected["transformers"],
                    ]:
                        continue
                return p
    return None


def run(py, stage, script, *args, env=None):
    status("running", stage=stage, interpreter=str(py))
    e = {
        **os.environ,
        "PYTHONUTF8": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "2",
        "DF_THREADS": "2",
        "TOKENIZERS_PARALLELISM": "false",
        **(env or {}),
    }
    e["PATH"] = str(ROOT / "tools/ocr/Library/bin") + os.pathsep + e.get("PATH", "")
    tess = ROOT / "tools/ocr/Library/bin/tesseract.exe"
    if tess.is_file():
        e["DF_TESSERACT"] = str(tess)
        search = list((ROOT / "tools/ocr").rglob("eng.traineddata"))
        if search:
            e["TESSDATA_PREFIX"] = str(search[0].parent)
    with (L / (stage + ".log")).open("a", encoding="utf8") as log:
        log.write("\n" + datetime.datetime.now(datetime.timezone.utc).isoformat() + "\n")
        log.flush()
        p = subprocess.run(
            [str(py), "-u", str(S / script), *args],
            cwd=ROOT,
            env=e,
            stdout=log,
            stderr=log,
        )
    if p.returncode:
        raise RuntimeError(f"{stage} returned {p.returncode}")


def available_mib():
    if os.name == "nt":
        import ctypes

        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (k, ctypes.c_ulonglong)
                for k in (
                    "total",
                    "available",
                    "page_total",
                    "page_available",
                    "virt",
                    "virt_available",
                    "extended",
                )
            ]

        m = Memory()
        m.length = ctypes.sizeof(m)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return int(m.available / 2**20)
    return (
        int(
            next(
                line.split()[1]
                for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemAvailable:")
            )
        )
        // 1024
    )


def acquire_gpu():
    streak = 0
    while streak < 2:
        if (ROOT / "pause_requested").exists():
            status("paused_by_user")
            time.sleep(30)
            continue
        try:
            x = device()
            x["host_available_mib"] = available_mib()
            clear = (
                not x["foreign_compute"]
                and x["host_available_mib"] >= 2650
                and x["free_mib"] > 6500
                and x["temperature"] <= 82
                and x["utilization"] < 20
            )
            streak = streak + 1 if clear else 0
            status("waiting_for_shared_gpu", samples=streak, **x)
        except Exception as exc:
            status("waiting_for_gpu_probe", error=repr(exc))
            streak = 0
        if streak < 2:
            time.sleep(20)


def complete_prefix(roles):
    meta = json.loads((T / "registry.json").read_text(encoding="utf8"))
    return all(
        (T / "prefix" / k / "index.json").exists() for k, v in meta.items() if v["role"] in roles
    )


def main():
    try:
        handle = lock()
    except OSError as error:
        if getattr(error, "winerror", None) in (32, 33, 36) or error.errno in (11, 13):
            print("The existing DocFlow-R worker owns this run.", flush=True)
            return
        raise
    py = None
    while py is None:
        if (ROOT / "inputs/layoutlmv3-base/model.safetensors").exists() and (
            ROOT / "inputs/layoutlmv3-base/vocab.json"
        ).exists():
            py = python_ready()
        if py is None:
            status("waiting_for_verified_inputs_and_runtime")
            time.sleep(30)
    if not (T / "source_ready.json").exists():
        run(py, "materialize", "materialize.py")
    if not (R / "service_fault_tests_anchor.json").exists():
        run(py, "service-faults", "bundle_service.py")
    roles = ["fit", "refresh", "dev", "acquisition", "calibration"]
    # Prepare an actual train-only subset even while the GPU is occupied; it is rematerialized for uniform device precision before the formal runs.
    if (
        not (R / "fits/ad-buy-form-17-pilot-cpu.json").exists()
        and available_mib() >= 4200
        and device()["foreign_compute"]
    ):
        probe = ROOT / "cpu-probe"
        probe.mkdir(exist_ok=True)
        if not (probe / "store").exists():
            for n in ["store", "inputs", "results"]:
                target = probe / n
                if n == "store":
                    target.mkdir(exist_ok=True)
                    for fn in ["registry.json"]:
                        shutil.copyfile(ROOT / n / fn, target / fn)
                    for sub in ["ocr", "development_labels"]:
                        targetsub = target / sub
                        targetsub.mkdir(exist_ok=True)
                        for fp in (ROOT / n / sub).glob("*.json"):
                            if not (targetsub / fp.name).exists():
                                shutil.copyfile(fp, targetsub / fp.name)
                elif n == "inputs":
                    # The preparer and pilot read the same source assets via their absolute input root.
                    target.mkdir(exist_ok=True)
                else:
                    target.mkdir(exist_ok=True)
        reg = json.loads((T / "registry.json").read_text(encoding="utf8"))
        env = {
            "DF_DEVICE": "cpu",
            "DF_CPU_PILOT_LOWMEM": "1",
            "DF_INPUTS": str(ROOT / "inputs"),
            "DOCFLOW_ROOT": str(probe),
            "DF_THREADS": "2",
        }
        try:
            run(
                py,
                "cpu-pilot-prefix",
                "cache.py",
                "--roles",
                "fit",
                "--corpus",
                "ad-buy-form",
                "--limit",
                "8",
                env=env,
            )
            run(py, "cpu-pilot", "network.py", env=env)
            f = probe / "results/fits/ad-buy-form-17-pilot-cpu.json"
            (R / "fits").mkdir(exist_ok=True)
            shutil.copyfile(f, R / "fits" / f.name)
        except Exception as e:
            # A CPU resource failure does not prevent the independent GPU measurement.
            put(R / "cpu_pilot_attempt.json", {"error": repr(e)})
    acquire_gpu()
    gpu = {"DF_DEVICE": "cuda", "DF_SHARED_GPU": "1"}
    if not complete_prefix(set(roles)):
        run(py, "gpu-development-prefix", "cache.py", "--device", "cuda", env=gpu)
    if not complete_prefix(set(roles)):
        raise RuntimeError("incomplete development prefixes, see cache_errors.jsonl")
    if not (R / "fits/ad-buy-form-17-pilot-cuda.json").exists():
        run(py, "gpu-pilot", "network.py", env=gpu)
    if not (R / "resource_receipt.json").exists():
        run(py, "resource-receipt", "resource_receipt.py", env=gpu)
    if not (R / "finish_freeze.json").exists():
        run(py, "models", "study.py", "models", "--device", "cuda", env=gpu)
    if not (R / "neural_profile_results.json").exists():
        run(py, "serving-profile", "profile_neural.py", env=gpu)
    if not complete_prefix({"final"}):
        run(
            py,
            "gpu-final-prefix",
            "cache.py",
            "--device",
            "cuda",
            "--roles",
            "final",
            env=gpu,
        )
    if not complete_prefix({"final"}):
        raise RuntimeError("incomplete final prefixes, see cache_errors.jsonl")
    if not all(
        (R / "final" / (c + ".json")).is_file() for c in ("ad-buy-form", "registration-form")
    ):
        run(py, "final-evaluation", "study.py", "final", "--device", "cuda", env=gpu)
    if not (R / "final_delivery_receipt.json").is_file():
        run(py, "final-verification", "final_evidence.py", env=gpu)
    receipt = json.loads((R / "final_delivery_receipt.json").read_text(encoding="utf-8"))
    status(
        "completed",
        results=["final/ad-buy-form.json", "final/registration-form.json"],
        delivery=receipt,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        status("error", error=repr(error), trace=traceback.format_exc())
        raise
