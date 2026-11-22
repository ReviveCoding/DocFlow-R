"""Exercise the full routing estimator on the frozen schema-anchor reference. Development evidence only."""

from collections import defaultdict, Counter
from data import *
from fields import *
from policy import *
from statistics_report import ci


def main():
    registry = read(STORE / "registry.json")
    out = {}
    for c in (AD, REG):
        local = [m for m in registry.values() if m["corpus"] == c]

        def which(role):
            return [m for m in local if m["role"] == role]

        def rule(m):
            doc = load_document(m["id"])
            ss = slots(doc)
            pr = heuristic(doc, ss)
            return doc, ss, pr

        def make_panel(m):
            f = STORE / "reference_router_panel" / (m["id"] + ".json")
            if f.exists():
                return read(f)
            d, ss, p = rule(m)
            items = panel(m, p)
            write(f, items)
            return items

        fit = [r for m in which("fit") for r in make_panel(m)]
        shared = fit_shared(fit)
        rr = [r for m in which("refresh") for r in make_panel(m)]
        cc = [e for m in which("calibration") for e in calibration_items(m, rule(m)[-1])]
        router = refresh(shared, rr, cc)
        docs = {}
        methods = list(POLICIES) + ["weighted_risk", "benefit_review_first"]
        for m in which("dev"):
            i = m["id"]
            d, ss, p = rule(m)
            g = load_labels(i, "dev")
            pts = scores(d, ss, p, router, 17)
            mp = row_mapping(d, ss, g)
            arms = {}
            for arm in methods:
                ass = actions(pts, arm)
                changed, events = apply_actions(m, d, ss, p, ass, g)
                sc = doc_score(d, ss, changed, g)
                change = Counter()
                for a, sid in ass:
                    s = next(s for s in ss if s["sid"] == sid)
                    gold = label_for(s, g, mp)
                    before = errtruth(d, s, p[sid], gold)
                    after = errtruth(d, s, changed[sid], gold)
                    if before is not None:
                        change["fixed"] += int(before and not after)
                        change["harmed"] += int(after and not before)
                assert (
                    len({sid for a, sid in ass}) == len(ass)
                    and max(Counter(a for a, sid in ass).values(), default=0) <= 1
                )
                arms[arm] = {"score": sc, "events": events, "transitions": dict(change)}
            docs[i] = arms
        ids_ = list(docs)
        D = {}
        for arm in methods:
            vv = [docs[i][arm] for i in ids_]
            e = [z for x in vv for z in x["events"]]
            D[arm] = {
                "mean_document_loss": float(np.mean([x["score"]["loss"] for x in vv])),
                "reviews": sum(z["action"] == "review" for z in e),
                "crops": sum(z["action"] == "crop" for z in e),
                "resolved_reviews": sum(
                    z["action"] == "review" and z["state"] != "unresolved" for z in e
                ),
                "fixed": sum(x["transitions"].get("fixed", 0) for x in vv),
                "harmed": sum(x["transitions"].get("harmed", 0) for x in vv),
            }
        out[c] = {
            "fit_fields": len(fit),
            "refresh_fields": len(rr),
            "calibration_fields": len(cc),
            "dev_documents": len(ids_),
            "methods": D,
            "documents": docs,
            "interpretation": "secondary development diagnostic; fixed raw extractor has no trainable parameters; deep OOF and final claims remain separate",
        }
        write(RES / "reference_router" / (c + ".json"), out[c])
        print(c, {k: round(v["mean_document_loss"], 4) for k, v in D.items()}, flush=True)
    write(
        RES / "reference_router_summary.json",
        {c: {k: v for k, v in data.items() if k != "documents"} for c, data in out.items()},
    )


if __name__ == "__main__":
    main()
