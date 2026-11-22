from collections import defaultdict
from types import SimpleNamespace
from data import *
from fields import schema, slots
from vrdu.benchmark_utils import DataUtils, evaluate


def official(c, ids, predictions, gold):
    assert set(ids) == set(predictions) == set(gold) and len(ids) == len(set(ids))
    classes, patterns = DataUtils.load_entity_name_info(
        DataUtils.__new__(DataUtils), str(IN / c / "meta.json")
    )
    ann = {}
    ex = {}
    for i in ids:
        g = gold[i]
        doc = load_document(i)
        ss = slots(doc)
        pr = predictions[i]

        def entity(x, is_pred=False):
            if is_pred:
                bb = [k / 1000 for k in x["box"]] if x.get("box") else [0.0, 0.0, 0.0, 0.0]
            else:
                bb = x["box"]
            p = x["page"]
            segs = [
                tuple(seg)
                for j in x["words"]
                if p < len(doc["pages"]) and j < len(doc["pages"][p])
                for seg in doc["pages"][p][j][2]
            ]
            return x["text"], tuple([p] + list(bb)), segs

        ann[i] = [(k, [entity(x) for x in vals]) for k, vals in g["single"].items()]
        ann[i] += [
            (tuple(row), [tuple(entity(v) for v in row.values())]) for row in g["rows"] if row
        ]
        items = []
        rowmask = defaultdict(dict)
        for s in ss:
            v = pr.get(s["sid"])
            if not v or not v["text"]:
                continue
            if s["row"] < 0:
                items.append((s["key"], entity(v, True)))
            else:
                rowmask[s["row"]][s["key"]] = entity(v, True)
        items.extend((tuple(r), tuple(r.values())) for r in rowmask.values())
        ex[i] = items
    benchmark = SimpleNamespace(
        annotations=ann,
        test_filenames=set(ids),
        entity_name_to_match_func=classes,
        appearance_pattern_to_entity_names=patterns,
    )
    return evaluate({"meta": {}, "results": ex}, benchmark)


def ci(docs, contrasts, registry):
    groups = defaultdict(list)
    for j, i in enumerate(docs):
        groups[registry[i]["duplicate_group"]].append(j)
    listg = list(groups.values())
    D = np.asarray(contrasts, dtype=float)
    ng = len(listg)
    means = D.mean(axis=0)
    res = {
        "documents": len(docs),
        "clusters": ng,
        "mean": means.tolist(),
        "scope": "descriptive" if ng < 20 else "document-conditional",
    }
    if ng < 2:
        return res
    tot = np.asarray([D[js].sum(axis=0) for js in listg])
    num = np.asarray([len(js) for js in listg])
    rng = np.random.default_rng(20261121)
    parts = []
    for _ in range(20):
        ix = rng.integers(0, ng, size=(1000, ng))
        parts.append(tot[ix].sum(axis=1) / num[ix].sum(axis=1)[:, None])
    draws = np.vstack(parts)
    lo, hi = np.quantile(draws, [0.00625, 0.99375], axis=0)
    res.update(
        adjusted_98_75=np.stack([lo, hi], axis=-1).tolist(),
        ordinary_95=np.quantile(draws, [0.025, 0.975], axis=0).T.tolist(),
        superior=[bool(ng >= 20 and x < 0) for x in hi],
        practical=[bool(ng >= 20 and x < -0.01) for x in hi],
    )
    return res


def calib(probs, correct):
    p = np.asarray(probs)
    y = np.asarray(correct)
    sort = np.argsort(-p, kind="stable")
    risk = np.cumsum(1 - y[sort]) / np.arange(1, len(y) + 1)
    bins = np.minimum(9, (p * 10).astype(int))
    return {
        "n": len(y),
        "brier": float(np.mean((p - y) ** 2)),
        "ece_10": float(
            sum(
                (bins == j).mean() * abs(p[bins == j].mean() - y[bins == j].mean())
                for j in range(10)
                if (bins == j).any()
            )
        ),
        "aurc": float(risk.mean()),
        "risk_at_coverage": {
            str(q): float(risk[max(0, int(q * len(y)) - 1)]) for q in [0.25, 0.5, 0.75, 1.0]
        },
    }
