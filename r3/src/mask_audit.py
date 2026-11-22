from data import AD, ROW, RES, write
from fields import make_slot
from supervision import arrays, make_frame
import numpy as np


def main():
    d = {
        "id": "fixture",
        "corpus": AD,
        "pages": [
            [
                ["order", [0, 0, 3, 3], []],
                ["123", [4, 0, 8, 3], []],
                ["gross", [8, 0, 10, 3], []],
                ["100", [10, 0, 13, 3], []],
                ["end", [13, 0, 16, 3], []],
            ]
        ],
    }
    ss = [
        make_slot("contract_num", 0, 0),
        make_slot("gross_amount", 0, 2),
        make_slot("flight_to", 0, 4),
    ]
    keys = {s["key"]: j for j, s in enumerate(ss)}
    bought = {
        ss[0]["sid"]: {
            "status": "present",
            "values": [{"text": "123", "page": 0, "words": [1], "box": [0, 0, 1, 1]}],
        },
        ss[2]["sid"]: {"status": "absent", "values": []},
    }
    owner = np.array([-1, 0, 1, 2, 3, 4, -1])
    y, p, r, act = arrays(owner, 0, False, make_frame(d, ss, False, bought, keys))
    tests = {
        "unbought_tokens_masked": y.tolist() == [-100, -100, 1, -100, -100, -100, -100],
        "approved_fields_only": act == set(bought),
        "queried_absence_presence_only": (5, 2, 0) in p,
        "no_unbought_relation": r == [],
        "only_bought_slot_presence": set(p) == {(1, 0, 1), (5, 2, 0)},
    }
    null, pr, rel, act = arrays(owner, 0, False, make_frame(d, ss, False, {}, keys))
    tests["replay_masks_all_acquisition_supervision"] = bool(
        np.all(null == -100) and not pr and not rel and not act
    )
    missing = {
        ss[0]["sid"]: {
            "status": "present",
            "values": [{"text": "unreadable", "page": 0, "words": [], "box": [0, 0, 1, 1]}],
        }
    }
    null, pr, _, act = arrays(owner, 0, False, make_frame(d, ss, False, missing, keys))
    tests["unalignable_present_trains_presence_only"] = bool(
        np.all(null == -100) and len(pr) == 1 and act == set(missing)
    )
    G = {"single": {"contract_num": bought[ss[0]["sid"]]["values"]}, "rows": []}
    y, pr, _, _ = arrays(owner, 0, True, make_frame(d, ss, True, {}, keys, G))
    tests["original_full_training_O_is_supervised"] = y.tolist() == [-100, 0, 1, 0, 0, 0, -100]
    assert all(tests.values()), tests
    write(RES / "mask_audit.json", {"passed": len(tests), "tests": tests})


if __name__ == "__main__":
    main()
