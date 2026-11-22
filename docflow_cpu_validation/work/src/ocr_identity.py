"""Keep cached crop results specific to the actual binary and English language data."""

from functools import lru_cache
from pathlib import Path
import os, re, shutil, subprocess
from data import digest, sha_file


@lru_cache(maxsize=4)
def reader_identity(executable, data_dir):
    binary = shutil.which(executable) or (executable if Path(executable).is_file() else None)
    if not binary:
        return {"reader": "unavailable", "tag": "unavailable"}
    exe = Path(binary).resolve()
    args = dict(text=True, encoding="utf-8", errors="replace", stderr=subprocess.STDOUT, timeout=12)
    version = subprocess.check_output([str(exe), "--version"], **args).splitlines()[0]
    report = subprocess.check_output([str(exe), "--list-langs"], **args)
    roots = [data_dir, "/usr/share/tesseract-ocr/5/tessdata"]
    location = re.search(r'"([^"]+)"', report)
    if location:
        roots.append(location[1])
    lang = next(
        (
            Path(p) / "eng.traineddata"
            for p in roots
            if p and (Path(p) / "eng.traineddata").is_file()
        ),
        None,
    )
    binary_hash = sha_file(exe)
    lang_hash = sha_file(lang) if lang else "missing"
    return {
        "reader": version,
        "binary_sha256": binary_hash,
        "english_sha256": lang_hash,
        "tag": digest(binary_hash + "|" + lang_hash),
        "has_eng": "eng" in report.splitlines(),
    }


def current_reader():
    return reader_identity(
        os.environ.get("DF_TESSERACT", "tesseract"), os.environ.get("TESSDATA_PREFIX", "")
    )
