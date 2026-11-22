"""Train the four pretrained LayoutLMv3 output blocks and the extraction, row and presence heads."""

from collections import defaultdict, Counter
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
import argparse, hashlib, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint, CheckpointFunction
from safetensors import safe_open
from transformers import LayoutLMv3Config
from transformers.models.layoutlmv3.modeling_layoutlmv3 import LayoutLMv3Encoder, LayoutLMv3Model
from data import (
    AD,
    REG,
    ROW,
    BASE,
    STORE,
    RES,
    IN,
    read,
    write,
    digest,
    load_document,
    load_labels,
    sha_file,
)
from fields import slots, schema, row_mapping, label_for, center, box_union, val

torch.set_num_threads(int(os.environ.get("DF_THREADS", "2")))
from guard import boundary
from supervision import arrays, make_frame

CHECK = BASE / "checkpoints"


class Extractor(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.keys = list(schema(c))
        self.idx = {k: j for j, k in enumerate(self.keys)}
        cfg = LayoutLMv3Config.from_pretrained(IN / "layoutlmv3-base")
        cfg.num_hidden_layers = 4
        self.encoder = LayoutLMv3Encoder(cfg)
        with (
            torch.no_grad(),
            safe_open(IN / "layoutlmv3-base/model.safetensors", framework="pt") as weights,
        ):
            for name, p in self.encoder.named_parameters():
                parts = name.split(".")
                if parts[0] == "layer":
                    parts[1] = str(int(parts[1]) + 8)
                else:
                    p.requires_grad_(False)
                p.copy_(weights.get_tensor("layoutlmv3.encoder." + ".".join(parts)))
        self.bio = nn.Linear(cfg.hidden_size, 1 + 2 * len(self.keys))
        self.presence = nn.Linear(cfg.hidden_size, len(self.keys))
        self.relation = nn.Linear(cfg.hidden_size, 32)
        self.rel_bias = nn.Parameter(torch.zeros(()))
        LayoutLMv3Model.init_visual_bbox(self)
        self.register_buffer("visual_positions", self.visual_bbox, persistent=False)

    def forward(self, hidden, box):
        n = len(box)
        device = hidden.device
        with torch.no_grad():
            pos = torch.cat(
                (torch.arange(n, device=device), torch.arange(len(hidden) - n, device=device))
            )[None]
            bb = torch.cat((box, self.visual_positions.to(device)), 0)[None]
            rel = self.encoder._cal_1d_pos_emb(pos).to(hidden.dtype)
            spatial = self.encoder._cal_2d_pos_emb(bb).to(hidden.dtype)
        h = hidden[None]
        for layer in self.encoder.layer:

            def call(t, module=layer):
                return module(t, None, None, False, rel_pos=rel, rel_2d_pos=spatial)[0]

            if self.training and os.environ.get("DF_STREAM_CPU") == "1":
                if not h.requires_grad:
                    h = h.detach().requires_grad_(True)
                h = CheckpointFunction.apply(call, True, h)
            else:
                h = checkpoint(call, h, use_reentrant=False) if self.training else call(h)
        h = h[0, :n]
        return self.bio(h).float(), self.presence(h).float(), self.relation(h).float()


def pairlog(a, b, bias):
    return (a * b).sum(-1) / math.sqrt(a.shape[-1]) + bias


def key_for(c, seed, arm):
    return f"{c}-{seed}-{arm}"


def path_for(c, seed, arm):
    return CHECK / (key_for(c, seed, arm) + ".pt")


@lru_cache(maxsize=24)
def document_frame(i):
    d = load_document(i)
    return d, slots(d)


def prefix_files(i):
    d = Path(os.environ.get("DF_PREFIX_ROOT", STORE / "prefix")) / i
    return [d / f for f in read(d / "index.json")["files"]]


def window(p, dev):
    with np.load(p) as z:
        h = torch.from_numpy(z["hidden"]).to(dev, device_dtype(dev))
        bb = torch.from_numpy(z["bbox"].astype(np.int64)).to(dev)
        own = z["owner"]
        pg = int(z["page"])
    return h, bb, own, pg


def device_dtype(dev):
    if dev.type == "cpu" and os.environ.get("DF_CPU_FP32") == "1":
        return torch.float32
    return torch.bfloat16 if dev.type == "cpu" or torch.cuda.is_bf16_supported() else torch.float16


def precision(dev):
    dtype = device_dtype(dev)
    return nullcontext() if dtype == torch.float32 else torch.autocast(dev.type, dtype=dtype)


def gold_frame(i, full, acquired, idx):
    doc, ss = document_frame(i)
    return make_frame(doc, ss, full, acquired, idx, load_labels(i, "fit") if full else None)


def targets(i, own, pg, full, frame, device):
    yy, pr, pairs, active = arrays(own, pg, full, frame)
    return torch.from_numpy(yy).to(device), pr, pairs, active


def step_window(model, p, frame, full, dev):
    h, bb, own, pg = window(p, dev)
    yy, pr, rel, active = targets(p.parent.name, own, pg, full, frame, dev)
    with precision(dev):
        bio, pp, rr = model(h, bb)
        loss = bio.sum() * 0
        if (yy >= 0).any():
            loss = loss + F.cross_entropy(bio, yy, ignore_index=-100)
        if pr:
            t, k, y = zip(*pr)
            loss = loss + 0.5 * F.binary_cross_entropy_with_logits(
                pp[list(t), list(k)], pp.new_tensor(y)
            )
        if rel:
            a, b, y = zip(*rel)
            scores = pairlog(rr[list(a)], rr[list(b)], model.rel_bias)
            loss = loss + 0.5 * F.binary_cross_entropy_with_logits(scores, scores.new_tensor(y))
    return loss, len(own), active


def schedule(train, acq, seed, epochs):
    original = [(i, p) for i in train for p in prefix_files(i)]
    extra = [(i, p) for i in acq for p in prefix_files(i)]
    for ep in range(epochs):
        key = lambda x: digest(f"{seed}/{ep}/{x[0]}/{x[1].name}")
        first = sorted(original, key=key)
        second = sorted(extra, key=key)
        for z, item in enumerate(first):
            a = z * len(second) // len(first)
            b = (z + 1) * len(second) // len(first)
            yield [(item[0], item[1], True)] + [(i, p, False) for i, p in second[a:b]]


def get_model(c, seed, device, ck=None):
    torch.manual_seed(seed)
    model = Extractor(c)
    if ck:
        model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
    return model.to(device)


def train(c, seed, arm, train_ids, acq_ids=(), acquired=None, dev="cpu", pilot_limit=0):
    marker = RES / "fits" / (key_for(c, seed, arm) + ".json")
    out = path_for(c, seed, arm)
    if marker.exists() and (pilot_limit or out.exists()):
        return read(marker)
    device = torch.device(dev)
    is_v1 = bool(acq_ids)
    model = get_model(c, seed, device, path_for(c, seed, "v0") if is_v1 else None)
    if pilot_limit and device.type == "cpu" and os.environ.get("DF_CPU_PILOT_LOWMEM") == "1":
        model.to(torch.bfloat16)
    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-5 if is_v1 else 3e-5,
        weight_decay=0.01,
        foreach=False,
    )
    labels = acquired or {}
    frames = {}
    observed = defaultdict(set)
    tokens = updates = forwards = 0
    ls = []
    t0 = time.perf_counter()
    trace = hashlib.sha256()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    resume = CHECK / (key_for(c, seed, arm) + ".resume.pt")
    saved_steps = 0
    elapsed = 0.0
    if resume.exists():
        ck = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng_cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(ck["rng_cuda"])
        saved_steps = ck["updates"]
        elapsed = ck["elapsed"]
        ls = ck["losses"]
        observed = defaultdict(set, {i: set(v) for i, v in ck["active"].items()})
        del ck
    for group in schedule(train_ids, acq_ids, seed, 2 if is_v1 else 3):
        if updates < saved_steps:
            for i, p, full in group:
                with np.load(p) as arr:
                    n = len(arr["owner"])
                tokens += n
                forwards += 1
                trace.update(f"{i}/{p.name}/{n}\n".encode())
            updates += 1
            continue
        boundary()
        optim.zero_grad(set_to_none=True)
        total_loss = 0.0
        for i, p, full in group:
            if i not in frames:
                frames[i] = gold_frame(i, full, labels.get(i, {}), model.idx)
            loss, n, active = step_window(model, p, frames[i], full, device)
            (loss / len(group)).backward()
            if not full:
                observed[i].update(active)
            total_loss += float(loss.detach())
            tokens += n
            forwards += 1
            trace.update(f"{i}/{p.name}/{n}\n".encode())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optim.step()
        updates += 1
        ls.append(total_loss / len(group))
        if updates == 1 or updates % 25 == 0:
            print(
                c,
                seed,
                arm,
                "updates",
                updates,
                "forwards",
                forwards,
                "tokens",
                tokens,
                "sec",
                round(time.perf_counter() - t0, 1),
                flush=True,
            )
        if pilot_limit and updates >= pilot_limit:
            break
        checkpoint_every = 1 if pilot_limit and os.environ.get("DF_ONE_STEP") == "1" else 96
        if updates % checkpoint_every == 0:
            optim.zero_grad(set_to_none=True)
            resume.parent.mkdir(exist_ok=True, parents=True)
            tmp = resume.with_suffix(".part")
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optim.state_dict(),
                    "updates": updates,
                    "elapsed": elapsed + time.perf_counter() - t0,
                    "losses": ls,
                    "active": {i: sorted(v) for i, v in observed.items()},
                    "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state() if device.type == "cuda" else None,
                },
                tmp,
            )
            os.replace(tmp, resume)
            if pilot_limit and os.environ.get("DF_ONE_STEP") == "1":
                print("CPU staged pilot update committed", updates, flush=True)
                raise SystemExit(75)
    for i, field_ids in labels.items():
        if set(field_ids) != observed[i]:
            raise ValueError(
                ("purchased and active field mismatch", i, set(field_ids) ^ observed[i])
            )
    if not pilot_limit:
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".pt.part")
        torch.save(model.state_dict(), tmp)
        os.replace(tmp, out)
    res = {
        "corpus": c,
        "seed": seed,
        "arm": arm,
        "train_documents": list(train_ids),
        "acq_documents": list(acq_ids),
        "optimizer_updates": updates,
        "nonpadding_tokens": tokens,
        "forward_windows": forwards,
        "forward_sha256": trace.hexdigest(),
        "device": str(device),
        "seconds": elapsed + time.perf_counter() - t0,
        "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20
        if device.type == "cuda"
        else None,
        "parameter_dtype": str(next(model.parameters()).dtype),
        "mean_training_loss": float(np.mean(ls)),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "active_labels": {i: sorted(v) for i, v in observed.items() if v},
        "checkpoint_sha256": None if pilot_limit else sha_file(out),
    }
    write(marker, res)
    resume.unlink(missing_ok=True)
    return res


@torch.inference_mode()
def decode(model, i, dev, geometry=False, raw=None):
    doc, ss = document_frame(i)
    device = torch.device(dev)
    model.eval()
    keys = model.keys
    if raw is None:
        raw = [{} for _ in doc["pages"]]
        for p in prefix_files(i):
            boundary()
            h, bb, own, pg = window(p, device)
            with precision(device):
                bio, pres, rela = model(h, bb)
            prob = bio.softmax(-1)
            pr, cl = prob.max(-1)
            pp = pres.sigmoid()
            ii = np.flatnonzero(own >= 0)
            a, b, pc, re = (
                cl[ii].cpu().tolist(),
                pr[ii].cpu().tolist(),
                pp[ii].cpu().numpy(),
                rela[ii].cpu().numpy(),
            )
            for j, t in enumerate(ii):
                raw[pg][int(own[t])] = (int(a[j]), float(b[j]), pc[j], re[j])
    preds = {}
    candidates = defaultdict(list)
    for pg, words in enumerate(doc["pages"]):
        current = []
        key = None

        def emit():
            if not current:
                return
            idx = [v[0] for v in current]
            confidence = math.exp(sum(math.log(max(1e-8, x[1])) for x in current) / len(current))
            v = val(
                " ".join(words[j][0] for j in idx),
                box_union([words[j][1] for j in idx]),
                pg,
                idx,
                confidence,
            )
            candidates[key].append(v)

        for j, w in enumerate(words):
            cl, prob, *_ = raw[pg].get(j, (0, 0))
            if cl == 0:
                emit()
                current = []
                key = None
                continue
            k = keys[(cl - 1) // 2]
            if (cl - 1) % 2 == 0 or k != key:
                emit()
                current = []
                key = k
            current.append((j, prob))
        emit()
    for s in ss:
        p = s["page"]
        anchor = raw[p].get(s["anchor"])
        absence = 1 - float(anchor[2][model.idx[s["key"]]]) if anchor else 0.0
        preds[s["sid"]] = val("", page=p, p=absence if absence >= 0.5 else 0.0)
    for k, vals in candidates.items():
        related = [s for s in ss if s["key"] == k]
        if k not in ROW:
            if related:
                best = max(vals, key=lambda v: v["conf"])
                preds[related[0]["sid"]] = best
            continue
        choices = []
        for j, v in enumerate(vals):
            p = v["page"]
            vy = center(v["box"])[1]
            for s in related:
                a = s["anchor"]
                if p != s["page"] or a < 0:
                    continue
                dy = abs(center(doc["pages"][p][a][1])[1] - vy)
                if dy > 35:
                    continue
                left = raw[p].get(v["words"][0])
                right = raw[p].get(a)
                rel = (
                    0.0
                    if geometry or left is None or right is None
                    else float(
                        np.clip(
                            np.dot(left[3], right[3]) / math.sqrt(32) + float(model.rel_bias), -8, 8
                        )
                    )
                )
                choices.append((v["conf"] - 0.025 * dy + 0.02 * rel, j, s["sid"]))
        taken = set()
        used = set()
        for _, j, sid in sorted(choices, reverse=True):
            if j not in taken and sid not in used:
                preds[sid] = vals[j]
                taken.add(j)
                used.add(sid)
    return preds, raw


def pilot():
    import sys

    c = AD
    reg = read(STORE / "registry.json")
    device = os.environ.get("DF_DEVICE", "cpu")
    ready = [
        i
        for i, v in reg.items()
        if v["corpus"] == c
        and v["role"] == "fit"
        and (Path(os.environ.get("DF_PREFIX_ROOT", STORE / "prefix")) / i / "index.json").exists()
    ]
    if not ready:
        raise RuntimeError("train-fit prefix unavailable")
    order = sorted(ready, key=lambda i: (reg[i]["pages"] != 1, digest(i + "pilot")))
    used = []
    for subset in [
        [i for i in order if reg[i]["pages"] == 1],
        [i for i in order if reg[i]["pages"] >= 2],
        [i for i in order if load_labels(i, "fit")["rows"]],
        order,
    ]:
        for i in subset:
            if i not in used:
                used.append(i)
                if subset is not order:
                    break
            if len(used) == 8:
                break
    print(train(c, 17, "pilot-" + device, used[:8], dev=device, pilot_limit=16), flush=True)


if __name__ == "__main__":
    pilot()
