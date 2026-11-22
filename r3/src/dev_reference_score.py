from statistics_report import official
from data import *
from fields import *


def main():
    reg = read(STORE / "registry.json")
    out = {}
    for c in (AD, REG):
        roster = [i for i, r in reg.items() if (r["corpus"], r["role"]) == (c, "dev")]
        pred = {}
        g = {}
        for i in roster:
            d = load_document(i)
            pred[i] = heuristic(d, slots(d))
            g[i] = load_labels(i, "dev")
        result = official(c, roster, pred, g)
        out[c] = {"n": len(roster), "official": result}
    write(RES / "anchor_official_dev.json", out)
    print(
        {c: [v["n"], v["official"]["micro_f1"], v["official"]["macro_f1"]] for c, v in out.items()}
    )


if __name__ == "__main__":
    main()
