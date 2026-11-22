"""Fetch committed public assets into an isolated working directory."""

from pathlib import Path
import hashlib, os, shutil, subprocess, zipfile

ROOT = Path(__file__).resolve().parents[1]
I = ROOT / "inputs"
V = "04a4df7ac5cc694e51c48115c03fe428f0e240cc"
M = "cfbbbff0762e6aab37086fdd4739ad14fe7d5db4"
HASH = {
    "ad-buy-form": "5fbf579a023e1068433f3115006da109145307cdd3e1b64346b92c959384ef36",
    "registration-form": "9dd5f711e34861bdf9a98e05415355b522439e8658fcef763ef8d9b6b50cdc49",
}


def fetch(url, p):
    if p.exists():
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".part")
    subprocess.run(
        [
            "curl.exe" if os.name == "nt" else "curl",
            "--retry",
            "5",
            "--retry-all-errors",
            "--fail",
            "-sSL",
            url,
            "-o",
            str(tmp),
        ],
        check=True,
    )
    os.replace(tmp, p)


def main():
    z = I / "vrdu_source.zip"
    fetch("https://codeload.github.com/google-research-datasets/vrdu/zip/" + V, z)
    with zipfile.ZipFile(z) as zipf:
        for f in zipf.infolist():
            parts = f.filename.split("/")[1:]
            if len(parts) < 3 or parts[0] not in HASH or parts[1] != "main" or f.is_dir():
                continue
            if len(parts) == 3 and parts[2] in ("dataset.jsonl.gz", "meta.json"):
                p = I / parts[0] / parts[2]
            elif len(parts) == 4 and parts[2] == "pdfs":
                p = I / "pdfs" / parts[0] / parts[3]
            else:
                continue
            if p.exists() and p.stat().st_size == f.file_size:
                continue
            p.parent.mkdir(exist_ok=True, parents=True)
            with zipf.open(f) as src, p.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    for c, h in HASH.items():
        assert hashlib.sha256((I / c / "dataset.jsonl.gz").read_bytes()).hexdigest() == h
    folder = I / "layoutlmv3-base"
    for name in [
        "model.safetensors",
        "config.json",
        "merges.txt",
        "preprocessor_config.json",
        "special_tokens_map.json",
        "tokenizer_config.json",
        "vocab.json",
    ]:
        if name == "special_tokens_map.json":
            continue
        fetch(
            "https://huggingface.co/microsoft/layoutlmv3-base/resolve/" + M + "/" + name,
            folder / name,
        )
    print("Source files ready", flush=True)


if __name__ == "__main__":
    main()
