"""Measure the selectable field frame and pre-final precision from training panels only."""

from collections import Counter
from scipy.stats import norm as normal
from data import *
from fields import *


def main():
    reg = read(STORE / "registry.json")
    out = {}
    for c in (AD, REG):
        docs = {}
        total = 0
        types = Counter()
        for i, v in reg.items():
            if v["corpus"] != c or v["role"] != "acquisition":
                continue
            d = load_document(i)
            ss = slots(d)
            can = [s for s in ss if s["anchor"] >= 0]
            assert len(can) == len({s["sid"] for s in can})
            docs[i] = len(can)
            types.update(s["key"] for s in can)
            total += len(can)
        A = sum(n > 0 for n in docs.values())
        K = min(2 * A, sum(min(4, n) for n in docs.values()), 100 if c == AD else 96)
        differences = []
        for i, v in reg.items():
            if v["corpus"] != c or v["role"] != "fit":
                continue
            obs = read(STORE / "reference_router_panel" / (i + ".json"))
            differences.append(
                float(
                    np.average(
                        [q["gains"]["review"] - q["gains"]["crop"] for q in obs],
                        weights=[q["w"] for q in obs],
                    )
                )
            )
        n = len(
            {
                v["duplicate_group"]
                for v in reg.values()
                if v["corpus"] == c and "utl" in v["cohorts"]
            }
        )
        sd = float(np.std(differences, ddof=1))
        half = float(normal.ppf(1 - 0.00625) * sd / (n**0.5))
        out[c] = {
            "candidate_documents": len(docs),
            "documents_with_a_queryable_slot_A": A,
            "candidate_slots_total": total,
            "slots_by_field": dict(types),
            "sum_per_doc_min4": sum(min(4, n) for n in docs.values()),
            "planned_K": K,
            "attempt_cap": min(total, math.ceil(1.25 * K)),
            "per_document_M": docs,
            "unresolved_labels_observed_in_acquisition": None,
            "precision_proxy": {
                "source": "train-fit document-level sampling-weighted mean of isolated oracle review gain minus crop gain under the fixed schema-anchor predictor",
                "n_training_documents": len(differences),
                "n_audited_final_document_groups": n,
                "sd_across_training_documents": sd,
                "projected_98_75_halfwidth": half,
                "target": 0.01,
                "scope": "illustrative train-only proxy; not a power calculation for the deep estimand or a final confidence interval",
            },
        }
    write(RES / "budget_feasibility.json", out)


if __name__ == "__main__":
    main()
