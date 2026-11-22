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

The check runs the original row-scoring and partial-label contracts on synthetic inputs, then exercises the real HTTP/SQLite service and compares it with offline prediction. It verifies the committed experiment counts and matched aggregate comparisons. Its temporary directory is independent of the experiment workspace. CI runs these checks on pushes and pull requests.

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
