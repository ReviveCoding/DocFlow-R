# DocFlow-R

DocFlow-R studies when a document extraction system should keep a prediction, reread a field, request review, or acquire a label for subsequent training. It evaluates advertising orders and registration forms in VRDU.

| Experiment | Finding | Scope |
|---|---|---|
| LayoutLMv3 fine-tuning and selective review | None of the four preregistered Ad-buy comparisons met the practical superiority criterion. Registration update reduced weighted loss by 0.05881 (95% CI 0.04882 to 0.06874). | 30 strict Ad-buy documents, 278 Registration documents from one previously observed form. Three seeds. |
| CPU Short Form name extraction | Foreign principal name F1 increased from 0.7550 with a single-line rule to 0.86895 with multiline boundaries on the same OCR. | 361 documents, 129 organizations, 341 positives. |
| Preserving advertising descriptions | Correct full rows went from 5,372 to 4,912 with constrained selection, then to 5,396 with description protection. | 255 previously evaluated documents, 3,744 unique gold rows, three seeds. |
| Page image reuse | Windows p95 fell from 4.4313 to 3.1918 seconds with matching outputs. | 59 documents, 10 paired process blocks, concurrency one. |

The new Amendment and Short Form cohorts have sealed predictions and no independently adjudicated scores. Human review time was not measured. The latest description and Amendment candidates remain experimental.

## Reproduce the release checks

Use Python 3.12 in a clean virtual environment from the repository root.

```sh
python -m pip install -r requirements-ci.txt
python tests/check_release.py
```

The default command runs both checks in CI. To isolate a failure, select one scope.

| Command | Inputs and checks |
|---|---|
| `python tests/check_release.py --scope tables` | Read the committed fit, cohort and contrast tables. Check the 36 core fits, matched row counts and four Ad-buy contrasts using only the standard library. |
| `python tests/check_release.py --scope contracts` | Use synthetic documents for two schemas in a temporary directory. Check row scoring, partial labels and agreement between the HTTP/SQLite service and offline prediction. |

To reproduce the measured training or latency results, first compare your original inputs with the [recorded source checksums](results/source_checksums.json).

## Research sources and reproduction

| Directory | Contents |
|---|---|
| r3/src, r3/protocol | DF-00 through DF-08 training, masking, acquisition, scoring, service, supervisor, and evaluation design |
| cpu_postprocessing | First CPU replay, acquisition audit and crop acceptance experiments |
| docflow_cpu_validation | Field and row postprocessing, CPU-only extraction and archive bootstrap |
| docflow_followup_exec | Grouped cross-fitting, label utility, relation supervision, selective rereads, serving code and study configuration |
| docflow_edits | Description protection and Amendment name selection, replay, serving and validation |
| results | Preregistered contrasts, per-fit receipts, aggregate row trajectories and original evidence checksums |

The three aggregate JSON tables and CPU tests run without the experimental datasets or model weights. Historical training and full replay require the original frozen inputs and environment. The [Korean technical report](docs/results-ko.md) describes the sequence, split definitions, exposures, and uncertainty. For a full replay use [the reproduction notes](docs/reproduction.md). The source-data and model licenses apply separately from this repository.

## Pretrained weights and inference

Run the predicted-net-benefit routers for advertising orders and registration forms with seeds 17, 41 and 73. Each model estimates field error risk and expected gains from rereading or human review.

[Download the weights](https://github.com/ReviveCoding/DocFlow-R/releases/tag/router-weights-v1) · [Run inference and reproduce the checks](WEIGHTS.md) · [Inference code](infer_router.py)
