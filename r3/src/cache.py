"""Build fixed, image-aware LayoutLMv3 prefix features with explicit word ownership."""

import argparse, os, sys, time, json, hashlib
from pathlib import Path
import fitz, numpy as np, torch
from PIL import Image
from transformers import (
    LayoutLMv3Config,
    LayoutLMv3Model,
    LayoutLMv3TokenizerFast,
    LayoutLMv3ImageProcessor,
)
from data import BASE, IN, STORE, RES, load_document, read, write, pdf_for, digest

torch.set_num_threads(int(os.environ.get("DF_THREADS", "4")))
from token_windows import windows
from guard import boundary


def paths(i):
    return Path(os.environ.get("DF_PREFIX_ROOT", STORE / "prefix")) / i


def get_meta(i):
    return read(paths(i) / "index.json")


def build_one(m, tok, processor, rec, device):
    start = time.monotonic()
    i = rec["id"]
    d = paths(i)
    d.mkdir(parents=True, exist_ok=True)
    if (d / "index.json").is_file():
        return get_meta(i)
    doc = load_document(i)
    files = []
    token_n = word_n = covered = 0
    pages = []
    with fitz.open(pdf_for(rec["corpus"], rec["name"])) as pdf:
        for page_idx, words in enumerate(doc["pages"]):
            if page_idx >= len(pdf):
                raise ValueError("source PDF page count differs from OCR")
            pg = pdf[page_idx]
            scale = min(2.0, 512 / max(pg.rect.width, pg.rect.height))
            pix = pg.get_pixmap(
                matrix=fitz.Matrix(scale, scale), colorspace=fitz.csRGB, alpha=False
            )
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            del pix
            fitz.TOOLS.store_shrink(100)
            pixel = processor(img, return_tensors="pt")["pixel_values"].to(
                device=device, dtype=next(m.parameters()).dtype
            )
            ws = windows(tok, words)
            word_n += len(words)
            pages.append({"page": page_idx, "word_count": len(words), "windows": len(ws)})
            for j, w in enumerate(ws):
                boundary()
                ids = torch.from_numpy(w["input_ids"].astype("int64")).to(device)[None]
                bb = torch.from_numpy(w["bbox"].astype("int64")).to(device)[None]
                with torch.inference_mode():
                    h = m(
                        input_ids=ids,
                        bbox=bb,
                        pixel_values=pixel,
                        attention_mask=torch.ones_like(ids),
                    ).last_hidden_state[0]
                fname = f"{page_idx:03d}-{j:03d}.npz"
                tmp = d / (fname + ".part")
                with tmp.open("wb") as f:
                    np.savez(
                        f,
                        hidden=h.cpu().to(torch.float16).numpy(),
                        bbox=w["bbox"],
                        owner=w["owner"],
                        input_ids=w["input_ids"],
                        page=np.int32(page_idx),
                    )
                tmp.replace(d / fname)
                files.append(fname)
                token_n += len(w["owner"])
                covered += int((w["owner"] >= 0).sum())
    out = {
        "id": i,
        "files": files,
        "pages": pages,
        "text_tokens_including_overlap": token_n,
        "words": word_n,
        "owned_words": covered,
        "seconds": time.monotonic() - start,
        "prefix_layers": 8,
        "fp_storage": "float16",
        "compute_dtype": str(next(m.parameters()).dtype),
        "device": str(device),
    }
    write(d / "index.json", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roles", default="fit,refresh,dev,acquisition,calibration")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--corpus", default="all")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if "final" in args.roles.split(",") and not (RES / "finish_freeze.json").exists():
        raise PermissionError("sealed final")
    reg = read(STORE / "registry.json")
    dev = torch.device(args.device)
    folder = IN / "layoutlmv3-base"
    dtype = (
        torch.float32
        if dev.type == "cpu" and os.environ.get("DF_CPU_FP32") == "1"
        else torch.bfloat16
        if dev.type == "cpu" or torch.cuda.is_bf16_supported()
        else torch.float16
    )
    cfg = LayoutLMv3Config.from_pretrained(folder)
    cfg.num_hidden_layers = 8
    m = LayoutLMv3Model.from_pretrained(folder, config=cfg, torch_dtype=dtype)
    m.to(dev).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    tok = LayoutLMv3TokenizerFast.from_pretrained(folder)
    proc = LayoutLMv3ImageProcessor.from_pretrained(folder, apply_ocr=False)
    roles = args.roles.split(",")
    items = [
        v
        for v in reg.values()
        if v["role"] in roles and (args.corpus == "all" or v["corpus"] == args.corpus)
    ]
    items.sort(key=lambda v: (roles.index(v["role"]), v["corpus"], digest(v["id"] + "cache")))
    if args.limit:
        items = items[: args.limit]
    for n, v in enumerate(items, 1):
        try:
            try:
                s = build_one(m, tok, proc, v, dev)
            except (RuntimeError, OSError, ValueError):
                fitz.TOOLS.store_shrink(100)
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                s = build_one(m, tok, proc, v, dev)
            if n < 5 or n % 10 == 0:
                print(
                    n,
                    len(items),
                    v["corpus"],
                    v["id"],
                    len(s["files"]),
                    round(s["seconds"], 2),
                    flush=True,
                )
        except Exception as e:
            failures = RES / "cache_errors.jsonl"
            failures.parent.mkdir(exist_ok=True, parents=True)
            with failures.open("a") as f:
                f.write(json.dumps({"id": v["id"], "error": repr(e)}) + "\n")
            print("CACHE_ERROR", v["id"], str(e)[:280], flush=True)
            if v["role"] == "final":
                write(
                    paths(v["id"]) / "index.json",
                    {
                        "id": v["id"],
                        "files": [],
                        "failed": True,
                        "stage": "fixed_input_encoder",
                        "error": str(e)[:280],
                    },
                )


if __name__ == "__main__":
    main()
