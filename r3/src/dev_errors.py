"""Reconstruct scored fields and attribute development differences to edit operations."""

from collections import Counter
from data import AD, REG, RES, STORE, load_document, load_labels, read, write
from fields import slots, heuristic, doc_score
from policy import apply_actions


def main():
    reg = read(STORE / "registry.json")
    out = {}
    for corpus in (AD, REG):
        original = read(RES / "reference_router" / (corpus + ".json"))["documents"]
        summary = {
            name: Counter()
            for name in (
                "keep_original",
                "raw_confidence",
                "calibrated_error_risk",
                "predicted_net_benefit",
                "weighted_risk",
            )
        }
        for document_id, row in original.items():
            doc = load_document(document_id)
            candidates = slots(doc)
            prediction = heuristic(doc, candidates)
            gold = load_labels(document_id, "dev")
            for name, totals in summary.items():
                actions = [(x["action"], x["sid"]) for x in row[name]["events"]]
                changed, _ = apply_actions(
                    reg[document_id], doc, candidates, prediction, actions, gold
                )
                score = doc_score(doc, candidates, changed, gold)
                assert abs(score["loss"] - row[name]["score"]["loss"]) < 1e-12
                totals.update(score["edit_counts"])
                for metric in [
                    "gold_mass",
                    "gold_cells",
                    "gold_rows",
                    "pred_rows",
                    "row_den",
                    "perfect_rows",
                    "weighted_errors",
                    "exact",
                ]:
                    totals[metric] += score[metric]
        out[corpus] = summary
    write(RES / "reference_error_decomposition.json", out)


if __name__ == "__main__":
    main()
