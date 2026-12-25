# DocFlow-R field routing models

Run the predicted-net-benefit routers for advertising orders and registration forms with seeds 17, 41 and 73. Each model estimates field error risk and expected gains from rereading or human review.

## Files and integrity

The JSON files hold the fitted tree splits, leaf values, linear corrections, risk classifier and calibrator, with SHA-256 identifiers for their original router objects. No document content, OCR text, external encoder, document-level outputs or serialized Python estimators are included.

Download [docflow-routers-weights-v1.zip](https://github.com/ReviveCoding/DocFlow-R/releases/download/router-weights-v1/docflow-routers-weights-v1.zip) and [SHA256SUMS](https://github.com/ReviveCoding/DocFlow-R/releases/download/router-weights-v1/SHA256SUMS) to a separate directory. From a clean checkout of this tag, run the following commands in a Linux shell. Set ASSETS to that directory and use an empty output directory.

~~~sh
ASSETS=/path/to/downloads
(cd "$ASSETS" && sha256sum -c SHA256SUMS) || exit 1
python -m zipfile -e "$ASSETS/docflow-routers-weights-v1.zip" weights
(cd weights && sha256sum -c CHECKSUMS.txt) || exit 1
~~~

## Inference and evaluation

Python 3.10 or newer is sufficient. Without a feature file the command uses an artificial vector with the first field selected.

~~~sh
python infer_router.py weights --corpus registration-form --seed 41
python infer_router.py weights --corpus ad-buy-form --seed 17 --features field.json
~~~

Use the JSON list returned by `feature(doc, slot, prediction)` in [the R3 policy](r3/src/policy.py). The first 14 values describe confidence, text and box availability, geometry, length, page position and field properties. Append the one-hot field indicator in the order of `fields` in the weight file. The two dimensions are 28 for advertising and 20 for registration. A review's net benefit subtracts the positive crop gain when rereading is feasible. Use `actions` in the original policy to enforce a document budget.

Run `python -m pip install -r requirements-ci.txt` then `python tests/check_release.py` to check the stored study tables and synthetic service. For a full replay use the registered VRDU splits, matching upstream field predictions and cohort definitions in `r3/`. Compare all three seeds under the original review limits. The field scores alone cannot reproduce extraction quality.

## Verification scope

All six exports matched the original fitted estimators on 128 generated feature vectors each. Maximum absolute difference across the three scores was below 1e-15. This check covers routing after extraction. The separate release audit verifies the archived tables and service contracts.
