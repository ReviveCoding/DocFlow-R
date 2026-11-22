"""Run scoring, selection and label boundary fixtures without seeing final contents."""

from collections import Counter
from data import *
from fields import *
from policy import actions
from statistics_report import ci, calib


def main():
    d = {
        "id": "fixture",
        "corpus": AD,
        "pages": [[["1", [0, 0, 8, 8], [[0, 1]]], ["12", [100, 100, 120, 120], [[2, 4]]]]],
    }

    def gt(t):
        return {"text": t, "page": 0, "box": [0.0, 0.0, 0.01, 0.01], "words": [0]}

    ss = [
        make_slot("contract_num", 0, 0),
        make_slot("channel", 0, 0, 0),
        make_slot("sub_amount", 0, 0, 0),
        make_slot("channel", 0, 1, 1),
        make_slot("sub_amount", 0, 1, 1),
    ]
    g = {
        "single": {"contract_num": [gt("100"), gt("00100")]},
        "rows": [
            {"channel": gt("x"), "sub_amount": gt("10")},
            {"channel": gt("z"), "sub_amount": gt("20")},
        ],
    }
    p = {
        s["sid"]: val(t, [0, 0, 10, 10], 0, [0], 0.8)
        for s, t in zip(ss, ["100", "z", "20", "x", "10"])
    }
    tests = {}
    s = doc_score(d, ss, p, g)
    tests["complete_reordered_rows_and_alternative_singleton"] = (
        s["loss"] == 0 and s["perfect_rows"] == 2 and s["gold_mass"] == 11
    )
    q = p.copy()
    q[ss[2]["sid"]] = val("99")
    tests["critical_substitution_once"] = doc_score(d, ss, q, g)["weighted_errors"] == 3
    tests["empty_output_retains_all_gold"] = doc_score(d, ss, {}, g)["loss"] == 1
    tests["assessed_all_absent_with_extra_has_positive_loss"] = (
        doc_score(d, ss, p, {"single": {}, "rows": []})["loss"] == 11
    )
    tests["empty_zero"] = doc_score(d, ss, {}, {"single": {}, "rows": []})["loss"] == 0
    aff = [
        {"sid": "a", "tie": "a", "review": 2, "crop": 4, "crop_ok": True},
        {"sid": "b", "tie": "b", "review": 1, "crop": -2, "crop_ok": True},
    ]
    tests["non_greedy_distinct_action_assignment"] = dict(
        actions(aff, "predicted_net_benefit")
    ) == {"review": "b", "crop": "a"}
    tests["keep_when_all_gains_negative"] = (
        actions([{**z, "crop": -1, "review": -1} for z in aff], "predicted_net_benefit") == []
    )
    tests["budget_zero_uses_zero_actions"] = actions(aff, "predicted_net_benefit", (0, 0)) == []
    reg = read(STORE / "registry.json")
    i = next(i for i, m in reg.items() if m["role"] == "acquisition")
    j = next(i for i, m in reg.items() if m["role"] == "final")
    for role, key in [("acquisition", i), ("final", j)]:
        try:
            load_labels(key, role)
            tests[role + "_generic_gold_block"] = False
        except PermissionError:
            tests[role + "_generic_gold_block"] = True
    scores = calib([0.9, 0.1], [1, 0])
    tests["AURC_Brier_ECE_conventions"] = (
        abs(scores["brier"] - 0.01) < 1e-12
        and abs(scores["aurc"] - 0.25) < 1e-12
        and abs(scores["ece_10"] - 0.1) < 1e-12
    )
    small = ci(
        ["a", "b"],
        [[-0.03], [0.01]],
        {"a": {"duplicate_group": "group"}, "b": {"duplicate_group": "group"}},
    )
    tests["one_independent_group_no_interval"] = (
        small["scope"] == "descriptive" and "adjusted_98_75" not in small
    )
    for c in [AD, REG]:
        for a in ["fit", "refresh", "acquisition", "calibration", "dev"]:
            train = {
                v["duplicate_group"] for v in reg.values() if v["corpus"] == c and v["role"] == a
            }
            other = {
                v["duplicate_group"]
                for v in reg.values()
                if v["corpus"] == c and v["role"] not in {a, "excluded"}
            }
            tests[c + "_" + a + "_source_disjoint"] = not bool(train & other)
    assert all(tests.values()), [k for k, v in tests.items() if not v]
    write(RES / "contract_fixtures.json", {"passed": len(tests), "tests": tests})


if __name__ == "__main__":
    main()
