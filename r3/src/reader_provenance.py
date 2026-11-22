"""Verify English OCR on a real, pre-action training crop and record the reader identity."""

import os
from pathlib import Path
import re
import shutil
import subprocess
from data import AD, BASE, STORE, RES, load_document, read, sha_file, write
from fields import heuristic, reread, slots


def main():
    private = BASE / "tools/ocr/Library/bin/tesseract.exe"
    if private.exists():
        exe = str(private)
        os.environ["PATH"] = str(private.parent) + os.pathsep + os.environ.get("PATH", "")
        languages = list((BASE / "tools/ocr").rglob("eng.traineddata"))
        if languages:
            os.environ["TESSDATA_PREFIX"] = str(languages[0].parent)
    else:
        exe = os.environ.get("DF_TESSERACT") or shutil.which("tesseract")
    if not exe:
        raise RuntimeError("reader executable missing")
    os.environ["DF_TESSERACT"] = exe
    version = subprocess.check_output(
        [exe, "--version"], text=True, encoding="utf-8", errors="replace"
    ).splitlines()[0]
    langs = subprocess.check_output(
        [exe, "--list-langs"],
        text=True,
        encoding="utf-8",
        errors="replace",
        stderr=subprocess.STDOUT,
    )
    if "eng" not in [x.strip() for x in langs.splitlines()]:
        raise RuntimeError("English OCR model missing")
    roots = [os.environ.get("TESSDATA_PREFIX", ""), "/usr/share/tesseract-ocr/5/tessdata"]
    match = re.search(r'"([^"]+)"', langs)
    if match:
        roots.append(match[1])
    weights = next(
        Path(p) / "eng.traineddata" for p in roots if p and (Path(p) / "eng.traineddata").exists()
    )
    registry = read(STORE / "registry.json")
    meta = next(m for m in registry.values() if m["corpus"] == AD and m["role"] == "fit")
    doc = load_document(meta["id"])
    candidates = slots(doc)
    slot = next(s for s in candidates if s["key"] == "contract_num")
    previous = heuristic(doc, [slot])[slot["sid"]]
    _, event = reread(doc, meta, slot, previous)
    assert event["state"] == "ok", event
    receipt = {
        "reader": version,
        "binary_sha256": sha_file(Path(exe)),
        "english_sha256": sha_file(weights),
        "training_doc": meta["id"],
        "receipt": event,
    }
    write(RES / "reader_provenance.json", receipt)
    print(version, weights.name, event["state"])


if __name__ == "__main__":
    main()
