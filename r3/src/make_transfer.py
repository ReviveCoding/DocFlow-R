from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import sys

root = Path(__file__).resolve().parents[1]
out = root / "wire.zip"
files = list((root / "src").rglob("*.py"))
files += [
    root / i
    for i in (
        "inputs/catalog.json",
        "store/registry.json",
        "results/preoutcome_controls.json",
        "results/source_audit.json",
        "results/representation_audit.json",
        "results/historical_replay.json",
    )
]
with ZipFile(out, "w", ZIP_DEFLATED, compresslevel=7) as z:
    for p in files:
        z.write(p, p.relative_to(root))
    for p in (root.parent / "deliverables").glob("DocFlow_R_*"):
        z.write(p, "protocol/" + p.name)
print(out.stat().st_size)
