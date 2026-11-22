from collections import Counter, defaultdict
from data import IN, RES, read, write, sha_file
import csv, numpy as np


def rows(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    root = IN / "legacy"
    cases = {r["page"]: r for r in read(root / "external_sources.json")}
    history = defaultdict(Counter)
    for p in rows(root / "page_changes.csv"):
        if (p["arm"], p["comparator"], p["dataset"]) == ("04", "02", "VRDU"):
            d = history[cases[p["page"]]["corpus"]]
            d["documents"] += 1
            d["fields"] += int(p["n"])
            d["net"] += int(p["net"])
    for p in rows(root / "geo_discordant_items.csv"):
        if p["page"] in cases:
            history[cases[p["page"]]["corpus"]][p["change"]] += 1
    for v in history.values():
        assert v["fix"] - v["loss"] == v["net"]
        v["delta_pp"] = 100 * v["net"] / v["fields"]
    assert (
        sum(v["net"] for v in history.values()) == 52
        and sum(v["fields"] for v in history.values()) == 287
    )
    r = IN / "rfdi_git/artifacts/v3_2/risk_control"
    records = rows(r / "per_case_risk_scores.csv")
    refs = {
        x["candidate"]: float(x["AURC"]) for x in rows(r / "retrospective_candidate_metrics.csv")
    }
    yy = np.array([x["document_has_critical_error"].lower() == "true" for x in records])
    risk = {}
    for col, ref in [
        ("R0_raw_confidence_risk", "R0_raw_confidence"),
        ("R1_current_heuristic_risk", "R1_current_heuristic"),
        ("R4_learned_risk", "R4_best_learned"),
    ]:
        scores = np.array([float(x[col]) for x in records])
        v = float(
            (np.cumsum(yy[np.argsort(scores, kind="stable")]) / np.arange(1, len(yy) + 1)).mean()
        )
        assert abs(v - refs[ref]) < 1e-10
        risk[ref] = v
    out = {
        "reproduction": "archived paired predictions; independent recomputation",
        "VERA": dict(history),
        "RFDI": {"documents": len(yy), "AURC": risk},
        "lineage": {
            str(p.name): sha_file(p)
            for p in [
                root / "page_changes.csv",
                root / "geo_discordant_items.csv",
                r / "per_case_risk_scores.csv",
            ]
        },
    }
    write(RES / "historical_replay.json", out)
    print(out)


if __name__ == "__main__":
    main()
