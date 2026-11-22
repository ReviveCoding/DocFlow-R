# Reproduction

Use the CPU check in the root README to validate a fresh checkout. The command uses two synthetic VRDU-shaped schemas, independent synthetic source groups, and one synthetic OCR page. The published training and latency numbers are historical measurements.

## Original environment

The main Windows runs used Python in the project-specific runtime, PyTorch 2.10.0+cu128, Transformers 4.50.3, PyMuPDF 1.26.6, and Tesseract 5.3.0 with English PSM 6. The earlier CPU reader used Tesseract 5.5.0. Training seeds are 17, 41 and 73. Keep the original checkpoints, frozen source bundles and official split inputs together when replaying the study.

The upstream dataset revision is [VRDU 04a4df7](https://github.com/google-research-datasets/vrdu/tree/04a4df7ac5cc694e51c48115c03fe428f0e240cc). The vendored scorer is from [Google Research 9394dfc](https://github.com/google-research/google-research/tree/9394dfc803d4e8e501c66b353ba40c9db7309b78/vrdu). Its source headers and [Apache 2.0 license](../third_party/Apache-2.0.txt) are included.

## Replay an existing run

On the dedicated Windows study machine, work from the original experiment directory with its frozen inputs, runtime and receipts. With both final scoring JSON files present, the original audit entry point is:

```powershell
.\runtime\Scripts\python.exe -u src\final_evidence.py
```

Check the resulting archive against the recorded digest in results/source_checksums.json. Use the original execution archive's matching, fits, queries and final subdirectories under results to trace individual comparisons. This release provides the archive digests and aggregate results. The code snapshot does not distribute raw PDFs, OCR caches, checkpoints or blind predictions.

For the CPU validation stage, the bootstrap entry point in this tree accepts the original R3 evidence ZIP and the first CPU postprocessing evidence ZIP; its --help lists the named arguments for the two source corpora. Run the bootstrap against a fresh workspace. The follow-up phases refer to the prior stage's frozen caches, parameters, folds, and predictions and must be restored in their original sibling directory layout. Design and application decisions are in [the follow-up design](followup-design-ko.md) and [the structure design](structure-design-ko.md). The original follow-up protocol bundle supplies short_form_development_presence.csv for the development-only replay. Keep sealed evaluation materials separate from development data.
