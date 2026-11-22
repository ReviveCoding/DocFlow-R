"""Respect existing compute work on the shared device. No foreign processes are changed."""

from pathlib import Path
import json, os, re, subprocess, time


def device():
    def out(*q):
        return subprocess.check_output(
            ["nvidia-smi", *q],
            text=True,
            errors="replace",
            timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    temp, util, free = map(
        int,
        out(
            "--query-gpu=temperature.gpu,utilization.gpu,memory.free",
            "--format=csv,noheader,nounits",
        )
        .splitlines()[0]
        .split(","),
    )
    entries = []
    for row in out("--query-compute-apps=pid,process_name", "--format=csv,noheader").splitlines():
        x = row.split(",", 1)
        if len(x) != 2:
            continue
        pid, process = int(x[0].strip()), x[1].strip().lower()
        base = process.replace("\\", "/").split("/")[-1]
        if pid != os.getpid() and (
            re.search(
                r"python|vmmem|llama|ollama|tensor|pytorch|cuda|nvcc|triton|compute|wslhost", base
            )
            or (os.name != "nt" and "xorg" not in base)
        ):
            entries.append([pid, base])
    return {"temperature": temp, "utilization": util, "free_mib": free, "foreign_compute": entries}


_last = 0.0
_interruptions = 0


def interruption_count():
    return _interruptions


def boundary():
    global _last, _interruptions
    if os.environ.get("DF_SHARED_GPU") != "1" or time.monotonic() - _last < 45:
        return
    _last = time.monotonic()
    while True:
        try:
            s = device()
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            _interruptions += 1
            print("GPU probe retry", type(error).__name__, flush=True)
            time.sleep(20)
            continue
        if not s["foreign_compute"] and s["temperature"] < 86:
            return
        _interruptions += 1
        print("GPU_YIELD", json.dumps(s), flush=True)
        time.sleep(25)
