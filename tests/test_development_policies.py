"""Regression for sharing development inputs across policy and capacity evaluations."""
import json
from pathlib import Path
from unittest.mock import Mock

import pytest


def test_policy_grid_preserves_results_and_can_resume(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    (tmp_path / "store").mkdir()
    registry = {key: dict(role="dev", template="fixture", count=1) for key in ("one", "two")}
    (tmp_path / "store" / "registry.json").write_text(json.dumps(registry))
    monkeypatch.setenv("DOCFLOW_ROOT", str(tmp_path))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "r3" / "src"))
    import study

    corpus, seed, roster = "ad-buy-form", 17, list(registry)
    router = object()
    monkeypatch.setattr(study, "REGISTRY", registry)
    slot = {"sid": "s", "key": "name", "row": -1}
    monkeypatch.setattr(study, "document_frame", lambda i: ({"pages": [[]]}, [slot]))
    monkeypatch.setattr(study, "load_labels", lambda *a, **kw: {})
    predictions = {i: {"s": {"conf": 0.5, "box": None, "err": 1}} for i in roster}
    infer = Mock(return_value=predictions)
    scores = Mock(return_value=[dict(sid="s", random=1, raw_confidence=1, calibrated_error_risk=.7,
                                     predicted_net_benefit=1, weighted_risk=1, crop=1, review=2,
                                     crop_ok=True, tie="s")])
    monkeypatch.setattr(study, "infer", infer)
    monkeypatch.setattr(study, "scores", scores)

    def apply(meta, doc, slots, pred, assignment, gold):
        return {"s": dict(pred["s"], err=int(not assignment))}, list(assignment)

    monkeypatch.setattr(study, "apply_actions", apply)
    monkeypatch.setattr(study, "doc_score", lambda doc, slots, pred, gold, detailed: {"loss": pred["s"]["err"]})
    monkeypatch.setattr(study, "row_mapping", lambda *args: {})
    monkeypatch.setattr(study, "label_for", lambda *args: {"values": []})
    monkeypatch.setattr(study, "errtruth", lambda doc, slot, value, q: value["err"])
    monkeypatch.setattr(study, "official", lambda c, ids, after, gold: {"n": len(ids)})

    def setup_dir(folder):
        monkeypatch.setattr(study, "RES", folder)
        failure = study.where(corpus, seed, "v0") / "failures" / "two.json"
        failure.parent.mkdir(parents=True)
        failure.write_text("{}")

    def outputs(folder):
        return {p.name: json.loads(p.read_text()) for p in (folder / "evaluations" / "dev").glob("*.json")}

    reference = tmp_path / "reference"
    setup_dir(reference)
    combinations = [(method, (1, 1)) for method in (*study.POLICIES, "weighted_risk", "benefit_review_first")]
    combinations += [(method, cap) for cap in ((0, 0), (1, 0), (0, 1))
                     for method in ("raw_confidence", "calibrated_error_risk", "predicted_net_benefit")]
    for method, cap in combinations:
        study.evaluate_cohort(corpus, seed, "v0", roster, "cpu", router, method, cap)

    optimized = tmp_path / "optimized"
    setup_dir(optimized)
    def run():
        infer.reset_mock()
        scores.reset_mock()
        study.evaluate_development_policies(corpus, seed, roster, "cpu", router)
        return infer.call_count, scores.call_count

    assert run() == (1, 2)
    assert outputs(reference) == outputs(optimized)
    assert all(result["documents"]["two"]["actions"] == [] for result in outputs(optimized).values())
    assert run() == (0, 0)
    output = next((optimized / "evaluations" / "dev").glob("*.json"))
    output.unlink()
    assert run() == (1, 2)
    assert outputs(reference) == outputs(optimized)
    output.write_text('{"documents": {}}')
    with pytest.raises(ValueError, match="roster mismatched"):
        run()
    assert infer.call_count == scores.call_count == 0
