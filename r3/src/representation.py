"""Audit token-to-word ownership, page identity and original-gold support on the development partition."""

import os

os.environ["USE_TORCH"] = "0"
from collections import Counter
from transformers import LayoutLMv3TokenizerFast
from data import *
from token_windows import windows
from fields import slots, row_mapping


def main():
    reg = read(STORE / "registry.json")
    tok = LayoutLMv3TokenizerFast.from_pretrained(IN / "layoutlmv3-base")
    out = collections.defaultdict(Counter)
    detail = []
    for i, m in reg.items():
        if m["role"] in ("final", "excluded"):
            continue
        doc = load_document(i)
        v = Counter(documents=1)
        v["multipage_documents"] = int(len(doc["pages"]) > 1)
        for page in doc["pages"]:
            wins = windows(tok, page)
            ids = [int(w) for win in wins for w in win["owner"] if w >= 0]
            assert len(ids) == len(set(ids)) and all(k < len(page) for k in ids)
            v.update(
                pages=1,
                windows=len(wins),
                words=len(page),
                owned_words=len(ids),
                long_pages=int(len(wins) > 1),
                nonpadding_tokens=sum(len(w["input_ids"]) for w in wins),
            )
        if m["role"] in ("fit", "refresh"):
            g = load_labels(i, m["role"])
            ss = slots(doc)
            mapping = row_mapping(doc, ss, g)
            spans = [v for a in g["single"].values() for v in a] + [
                v for row in g["rows"] for v in row.values()
            ]
            v.update(
                train_gold_cells=len(spans),
                train_aligned_cells=sum(bool(x["words"]) for x in spans),
                train_gold_rows=len(g["rows"]),
                train_mapped_rows=len(set(x for x in mapping.values() if x is not None and x >= 0)),
            )
        out[m["corpus"]].update(v)
        detail.append({"id": i, "role": m["role"], **dict(v)})
    for c, v in out.items():
        assert v["owned_words"] == v["words"], (c, v)
    write(
        RES / "representation_audit.json",
        {"counts": dict(out), "by_document": detail, "final_evaluated": False},
    )
    print(dict(out))


if __name__ == "__main__":
    main()
