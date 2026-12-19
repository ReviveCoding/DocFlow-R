"""Run the released contracts without private documents, weights or GPU access."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "r3" / "src"


def check_aggregate_results():
    load = lambda name: json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))
    fits = [row for row in load("fits.json") if row["core_fit"]]
    assert len(fits) == 36
    assert len({row["checkpoint_sha256"] for row in fits}) == 36
    assert all(len(bytes.fromhex(row["checkpoint_sha256"])) == hashlib.sha256().digest_size for row in fits)
    assert sum(row["updates"] for row in fits) == 31659
    assert sum(row["tokens"] for row in fits) == 19442811
    # The archived rows use the original Korean label for the neural mixture.
    neural_mixture = "신경망 혼합"
    mixed = next(row for row in load("paths.json") if row["cohort"] == neural_mixture)
    assert mixed["protected_rows"] - mixed["before_rows"] == 24
    assert mixed["protected_rows"] - mixed["c11_rows"] == 484
    assert mixed["repeated_gold_rows"] == mixed["seeds"] * mixed["unique_gold_rows"]
    strict = [r for r in load("hyp.json") if r["corpus"] == "ad-buy-form" and r["split"] == "utl"]
    assert {r["contrast"] for r in strict} == {"C1", "C2", "C3", "C4"}
    assert all(r["hi9875"] >= -0.01 for r in strict)
    assert math.isclose(strict[0]["delta"], -0.00573545, abs_tol=1e-8)


def run_contracts(work):
    store = work / "store"
    (store / "ocr").mkdir(parents=True)
    schemas = ROOT / "docflow_cpu_validation" / "evidence" / "schema"
    shutil.copytree(schemas, work / "inputs")
    registry = {}
    for corpus in ("ad-buy-form", "registration-form"):
        for role in ("fit", "refresh", "acquisition", "calibration", "dev", "final"):
            key = corpus + "-" + role
            registry[key] = dict(id=key, corpus=corpus, role=role, duplicate_group=key)
            if role == "dev":
                words = [["Contract", [50, 25, 105, 48], []], ["123", [120, 25, 155, 48], []]]
                (store / "ocr" / (key + ".json")).write_text(json.dumps(dict(id=key,corpus=corpus,pages=[words])))
    (store / "registry.json").write_text(json.dumps(registry))
    env = dict(os.environ, DOCFLOW_ROOT=str(work), DF_INPUTS=str(work / "inputs"), CUDA_VISIBLE_DEVICES="")
    for script in ("contracts.py", "mask_audit.py", "bundle_service.py"):
        subprocess.run([sys.executable, str(SRC / script)], env=env, cwd=work, check=True)
    for name in ("contract_fixtures", "mask_audit", "service_fault_tests_anchor"):
        result = json.loads((work / "results" / (name + ".json")).read_text())
        checks = result.get("tests") or result["results"]
        assert checks and all(checks.values()), (name, checks)
        print(f"{name}: {len(checks)} passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("all", "tables", "contracts"), default="all",
                        help="Check recorded tables, run synthetic contracts, or do both.")
    args = parser.parse_args()
    if args.scope in ("all", "tables"):
        check_aggregate_results()
        print("Recorded tables passed")
    if args.scope in ("all", "contracts"):
        with tempfile.TemporaryDirectory() as temp:
            run_contracts(Path(temp))
