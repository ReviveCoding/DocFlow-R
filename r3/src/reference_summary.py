from data import *
from statistics_report import ci


def main():
    r = read(STORE / "registry.json")
    out = {}
    for c in (AD, REG):
        a = read(RES / "reference_router" / (c + ".json"))["documents"]
        ids = sorted(a)
        names = ["keep_original", "raw_confidence", "calibrated_error_risk", "weighted_risk"]
        diff = [
            [
                a[i]["predicted_net_benefit"]["score"]["loss"] - a[i][p]["score"]["loss"]
                for p in names
            ]
            for i in ids
        ]
        out[c] = {
            "comparators": names,
            "treatment": "predicted_net_benefit",
            "scope": "development, frozen anchor extractor; no claim on final data",
            "paired": ci(ids, diff, r),
        }
    write(RES / "reference_dev_paired.json", out)


if __name__ == "__main__":
    main()
