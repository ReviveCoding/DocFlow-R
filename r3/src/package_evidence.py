"""Package executed evidence, input hashes, and the runnable study without copying public model weights."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from datetime import datetime, timezone
import platform, json, hashlib
from data import BASE, IN, STORE, RES, read


def main():
    out = BASE.parent / "deliverables"
    out.mkdir(exist_ok=True)
    dest = out / "DocFlow_R_Execution_Evidence.zip"
    required = [
        "source_audit",
        "preoutcome_controls",
        "representation_audit",
        "historical_replay",
        "anchor_evaluation",
        "anchor_official_dev",
        "reference_router_summary",
        "reference_dev_paired",
        "anchor_profile_results",
        "service_fault_tests_anchor",
        "contract_fixtures",
    ]
    assert all((RES / (r + ".json")).exists() for r in required)
    files = [(p.relative_to(BASE).as_posix(), p) for p in (BASE / "src").rglob("*.py")]
    files.extend(
        (p.relative_to(BASE).as_posix(), p)
        for p in RES.rglob("*")
        if p.is_file() and p.suffix in [".json", ".csv", ".txt", ".jsonl"]
    )
    files.extend(
        (p.relative_to(BASE).as_posix(), p)
        for p in (BASE / "logs").glob("*.log")
        if p.name
        in {
            "prefix.log",
            "data.log",
            "pilot_lowmem.log",
            "cpu_pilot_stream.log",
            "reference_router.log",
            "anchor_last.log",
            "anchor_official.log",
        }
    )
    for p in [
        STORE / "registry.json",
        IN / "catalog.json",
        *[IN / c / "meta.json" for c in ["ad-buy-form", "registration-form"]],
        *(IN / "legacy").glob("*.csv"),
        *(IN / "legacy").glob("*.json"),
        *(IN / "rfdi_git/artifacts/v3_2/risk_control").glob("per_case_risk_scores.csv"),
        *(IN / "rfdi_git/artifacts/v3_2/risk_control").glob("retrospective_candidate_metrics.csv"),
    ]:
        files.append((p.relative_to(BASE).as_posix(), p))
    for folder in ["reference_router_panel", "reruns"]:
        files.extend((p.relative_to(BASE).as_posix(), p) for p in (STORE / folder).rglob("*.json"))
    for p in out.glob("DocFlow_R_*"):
        if p.name in [
            "DocFlow_R_Final_Experiment_Design_KO.md",
            "DocFlow_R_Experiment_Protocol_v1_1.json",
        ]:
            files.append(("protocol/" + p.name, p))
    info = """# DocFlow-R experimental evidence
The committed project specifications are under protocol/. results/ contains observed measurements and pre-outcome registrations. Source archives and 501 MB of pretrained weights are fetched with src/prepare_sources.py. The held-out annotations and model inputs are rebuilt locally from public VRDU sources. No downloaded PDF or model weights are redistributed in this packet. The original protocol describes earlier design-state metadata. Actual results are in results/.

Run from the directory containing src/, inputs/, results/ and store/. Dependencies used for CPU reference evidence were Python 3.12, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, PyMuPDF 1.26.6, editdistance 0.8.1, Tesseract 5.5.0 English, PyTorch 2.7.1+cpu and Transformers 4.50.3. The permanent GPU worker uses its recorded installation. Use an installed CUDA PyTorch build for GPU work. A private Windows setup can reuse its own verified interpreter. Initial OCR is the published VRDU output. On the measured Windows host, conda-forge Tesseract 5.3.0 used English weights with the same digest as on the CPU reference host. Its libtiff package requested libdeflate.dll while the compatible installed package supplied deflate.dll. The study used the identical binary under that additional name only in its private OCR environment. The Windows reader and package fingerprints are in results/hardware/.

python src/prepare_sources.py
python src/materialize.py
python src/legacy.py
python src/representation.py
python src/contracts.py
python src/mask_audit.py
python src/reader_provenance.py
python src/dev_reference_score.py
python src/anchor_evaluation.py
python src/dev_routing_reference.py
python src/reference_summary.py
python src/bundle_service.py
python src/profile_anchor.py

For a fresh GPU host use DF_DEVICE=cuda and one idle GPU; the source-ready and resource receipts gate the neural study. Build the GPU development prefix with src/cache.py --device cuda, run src/network.py for the train-only measurement, then src/resource_receipt.py, src/study.py models --device cuda, src/profile_neural.py, src/cache.py --device cuda --roles final, and src/study.py final --device cuda. src/supervise.py orchestrates these steps on the registered workstation.

All studies share the same immutable roster. A table tagged reference_router is a development diagnostic on the schema-anchor predictor. It does not identify the performance of the trainable LayoutLMv3 extractor, the acquisition C2 to C4 contrasts or a production service. The existing project records for R-FDI and VERA are replayed separately. See the Korean report for the scope of completed stages.
"""
    manifest = {
        n: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for n, p in files
    }
    with ZipFile(dest, "w", ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("README.md", info)
        z.writestr("checksums.json", json.dumps(manifest, indent=1))
        for name, path in files:
            z.write(path, name)
    with ZipFile(dest) as z:
        assert z.testzip() is None and len(z.namelist()) == len(set(z.namelist()))
    print(dest, len(files), dest.stat().st_size)


if __name__ == "__main__":
    main()
