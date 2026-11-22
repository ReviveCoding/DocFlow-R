"""Train-only CPU pilot with standard AdamW moments streamed from disk and bounded activation memory."""

from pathlib import Path
import os, time, math, shutil, subprocess, sys

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
import numpy as np
from data import BASE, RES, STORE, AD, read, write, digest, load_labels


def one():
    import torch
    from network import get_model, prefix_files, step_window, gold_frame, schedule

    torch.set_num_threads(1)
    device = torch.device("cpu")
    reg = read(STORE / "registry.json")
    root = BASE / "checkpoints/cpu_stream_pilot"
    root.mkdir(exist_ok=True, parents=True)
    prog = root / "state.json"
    if not prog.exists():
        ready = sorted(
            [
                i
                for i, v in reg.items()
                if (v["role"], v["corpus"]) == ("fit", AD)
                and (STORE / "prefix" / i / "index.json").exists()
            ],
            key=lambda i: digest("cpu-pilot" + i),
        )
        ids = []
        for condition in [
            lambda i: reg[i]["pages"] == 1,
            lambda i: reg[i]["pages"] > 1,
            lambda i: bool(load_labels(i, "fit")["rows"]),
        ]:
            ids += next(([i] for i in ready if i not in ids and condition(i)), [])
        ids = (ids + [i for i in ready if i not in ids])[:8]
        write(
            prog, {"step": 0, "ids": ids, "seconds": 0.0, "losses": [], "tokens": 0, "windows": []}
        )
    state = read(prog)
    n = state["step"]
    ids = state["ids"]
    if n >= 16:
        return
    stream = schedule(ids, [], 17, 3)
    chosen = None
    for j, group in enumerate(stream):
        if j == n:
            chosen = group[0]
            break
    i, p, full = chosen
    start = time.perf_counter()
    last = root / str(n)
    nextdir = root / str(n + 1)
    nextdir.mkdir(exist_ok=True)
    model = get_model(AD, 17, device)
    model.train()
    if n:
        model.load_state_dict(
            torch.load(last / "model.pt", weights_only=True, map_location="cpu", mmap=True)
        )
        torch.set_rng_state(torch.load(last / "rng.pt", weights_only=True))
    frame = gold_frame(i, True, {}, model.idx)
    loss, nt, _ = step_window(model, p, frame, True, device)
    loss.backward()
    params = [q for q in model.parameters() if q.requires_grad and q.grad is not None]
    off = 0
    length = sum(param.numel() for param in model.parameters() if param.requires_grad)
    nxt = np.memmap(nextdir / "moments.f32", mode="w+", dtype=np.float32, shape=(length, 2))
    prev = (
        np.memmap(last / "moments.f32", mode="r", dtype=np.float32, shape=(length, 2))
        if n
        else None
    )
    counts = state.get("param_updates", {})
    norm = math.sqrt(sum(float(p.grad.double().norm()) ** 2 for p in params))
    clip = min(1.0, 1.0 / (norm + 1e-6))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            q = param.reshape(-1)
            size = q.numel()
            if param.grad is None:
                if prev is not None:
                    nxt[off : off + size] = prev[off : off + size]
            else:
                g = param.grad.detach().reshape(-1)
                step = counts[name] = counts.get(name, 0) + 1
                for pos in range(0, size, 131072):
                    end = min(size, pos + 131072)
                    dest = slice(off + pos, off + end)
                    grad = g[pos:end].float().numpy() * clip
                    mn = nxt[dest, 0]
                    vn = nxt[dest, 1]
                    if prev is None:
                        mn[:] = 0.1 * grad
                        vn[:] = 0.001 * grad * grad
                    else:
                        mn[:] = 0.9 * prev[dest, 0] + 0.1 * grad
                        vn[:] = 0.999 * prev[dest, 1] + 0.001 * grad * grad
                    update = (mn / (1 - 0.9**step)) / (np.sqrt(vn / (1 - 0.999**step)) + 1e-8)
                    q[pos:end].mul_(1 - 3e-5 * 0.01).add_(torch.from_numpy(update), alpha=-3e-5)
            param.grad = None
            off += size
    nxt.flush()
    del nxt, prev
    torch.save(model.state_dict(), nextdir / "model.pt")
    torch.save(torch.get_rng_state(), nextdir / "rng.pt")
    state.update(
        step=n + 1,
        seconds=state["seconds"] + time.perf_counter() - start,
        tokens=state["tokens"] + nt,
        param_updates=counts,
    )
    state["losses"].append(float(loss.detach()))
    state["windows"].append([i, p.name, nt])
    write(prog, state)
    if n and last.exists():
        shutil.rmtree(last)
    if n + 1 == 16:
        write(
            RES / "cpu_pilot_streamed.json",
            {
                "device": "CPU, float32 master and moments, bf16 forward, clipped AdamW with mmap states",
                "updates": 16,
                "documents": ids,
                "windows": state["windows"],
                "nonpadding_tokens": state["tokens"],
                "training_seconds_excluding_interpreter_start": state["seconds"],
                "losses": state["losses"],
                "scope": "train-only engineering measurement; full GPU R3 measured separately",
            },
        )
    print("CPU pilot", n + 1, nt, time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    if "--one" in sys.argv:
        one()
    else:
        for _ in range(16):
            if (RES / "cpu_pilot_streamed.json").exists():
                break
            subprocess.run([sys.executable, __file__, "--one"], check=True)
