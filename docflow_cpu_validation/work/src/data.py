"""VRDU document identities, blinded split audit and fixed OCR representation."""

from __future__ import annotations
import collections, csv, gzip, hashlib, json, math, os, re, shutil, subprocess, sys, unicodedata
from pathlib import Path

try:
    import numpy as np
except ModuleNotFoundError:
    np = None  # Source materialization only uses the standard library.

BASE = Path(os.environ.get("DOCFLOW_ROOT", Path(__file__).resolve().parents[1]))
IN = Path(os.environ.get("DF_INPUTS", BASE / "inputs"))
STORE = BASE / "store"
RES = BASE / "results"
AD = "ad-buy-form"
REG = "registration-form"
ROW = ("channel", "program_desc", "program_start_date", "program_end_date", "sub_amount")
ANCHORS = set(
    "order contract gross net agency advertiser station property total amount billing address product contract number invoice sales representative market estimate flight from to date program description channel name start end period rate spot broadcast television budget time weekdays line price quantity schedule registration registrant statement department justice foreign principal agent amendment signer title".split()
)


def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def write(p, x):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(
        json.dumps(x, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf8"
    )
    os.replace(tmp, p)


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def norm(s):
    return " ".join(unicodedata.normalize("NFC", str(s)).casefold().split())


def load_document(i):
    return read(STORE / "ocr" / f"{i}.json")


def load_labels(i, role, *, final=False):
    if role in ("fit", "refresh", "calibration", "dev"):
        return read(STORE / "development_labels" / f"{i}.json")
    if final and role == "final" and (RES / "finish_freeze.json").exists():
        return read(STORE / "final_vault" / f"{i}.json")
    raise PermissionError("Gold requested outside a registered source role")


def pdf_for(c, name):
    p = IN / "pdfs" / c / name
    if p.exists():
        return p
    return IN / "vrdu_git" / c / "main/pdfs" / name


def sha_file(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


class Groups:
    def __init__(self, ids):
        self.parent = {i: i for i in ids}

    def root(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def identity_scan(row, c):
    name = row["filename"]
    tokens = []
    fp = set()
    for p, page in enumerate(row["ocr"]["pages"]):
        for w in page.get("tokens", []):
            word = norm(w.get("text", ""))
            tokens.append(word)
            if p == 0:
                t = re.sub("[^a-z]", "", word)
                if t in ANCHORS and len(w.get("bbox", [])) == 5:
                    _, x, y, X, Y = w["bbox"]
                    fp.add(f"{t}@{int((x + X) * 10)}:{int((y + Y) * 12)}")
    f = pdf_for(c, name)
    docid = digest(c + "\0" + name)[:24]
    return {
        "id": docid,
        "name": name,
        "corpus": c,
        "pages": len(row["ocr"]["pages"]),
        "count": len(tokens),
        "pdf_sha256": sha_file(f) if f.is_file() else None,
        "text_digest": digest(" ".join(tokens)),
        "text": " ".join(tokens),
        "fp": fp,
    }


def template_suffix(name):
    for k in ("Amendment", "Short-Form", "Dissemination Report"):
        if name.endswith("_" + k + ".pdf"):
            return k
    return "unknown"


def by_quotas(ids, meta, roles, parts, salt):
    groups = collections.defaultdict(list)
    for i in ids:
        groups[meta[i]["duplicate_group"]].append(i)
    strata = collections.defaultdict(list)
    for g, ii in groups.items():
        strata[sorted(meta[i]["template"] for i in ii)[0]].append((g, ii))
    total = len(ids)
    target = np.asarray(parts) * total
    used = np.zeros(len(parts))
    assigned = {}
    for st, gg in sorted(strata.items(), key=lambda kv: (-sum(len(a[1]) for a in kv[1]), kv[0])):
        local = np.zeros(len(parts))
        local_targets = np.asarray(parts) * sum(len(ii) for _, ii in gg)
        for g, ii in sorted(
            gg,
            key=lambda item: digest(
                "docflow-r-v1.1|" + salt + "|" + meta[item[1][0]]["corpus"] + "|" + item[0]
            ),
        ):
            # Protect global targets across singleton strata, then use the stratum deficit.
            options = np.flatnonzero(target - used >= len(ii) - 1e-8)
            if not len(options):
                options = np.flatnonzero((target - used) == max(target - used))
            j = max(
                options,
                key=lambda j: (
                    round(float(local_targets[j] - local[j]), 10),
                    round(float(target[j] - used[j]), 10),
                    -j,
                ),
            )
            for i in ii:
                assigned[i] = roles[j]
            used[j] += len(ii)
            local[j] += len(ii)
    return assigned


def score_fp(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def flatten_gold(raw, pages):
    singles = {}
    rows = []

    def cv(v):
        s, bb, segments = v
        page = int(bb[0])
        ids = []
        if 0 <= page < len(pages):
            for wi, w in enumerate(pages[page]):
                if any(max(a, c) < min(b, d) for a, b in segments for c, d in w[2]):
                    ids.append(wi)
        return {"text": s, "page": page, "box": bb[1:], "words": ids}

    for k, vs in raw:
        if isinstance(k, str):
            if vs:
                singles.setdefault(k, []).extend(cv(v) for v in vs)
        else:
            for group in vs:
                if len(k) != len(group):
                    continue
                r = {key: cv(v) for key, v in zip(k, group) if key in ROW}
                if r:
                    rows.append(r)
    return {"single": singles, "rows": rows}


def write_representation(row, rec):
    pages = []
    for page in row["ocr"]["pages"]:
        words = []
        for t in page.get("tokens", []):
            text = t.get("text", "").strip()
            box = t.get("bbox", [])
            if text and len(box) == 5:
                words.append(
                    [
                        text,
                        [max(0, min(1000, round(1000 * v))) for v in box[1:]],
                        t.get("segments") or [],
                    ]
                )
        pages.append(words)
    i = rec["id"]
    write(STORE / "ocr" / f"{i}.json", {"id": i, "corpus": rec["corpus"], "pages": pages})
    gold = flatten_gold(row["annotations"], pages)
    role = rec["role"]
    folder = (
        "final_vault"
        if role == "final"
        else "acquisition_vault"
        if role == "acquisition"
        else "development_labels"
    )
    write(STORE / folder / f"{i}.json", gold)


def main():
    from scipy.sparse import triu
    from sklearn.feature_extraction.text import HashingVectorizer

    cat = read(IN / "catalog.json")
    spl = cat["splits"]
    new = {}
    for c, prefix, aux in ((AD, 2, [0, 1]), (REG, 6, [3, 5])):
        official = spl[prefix]
        prior = {k["id"] for p in cat["prior"] for k in p["ids"] if k["corpus"] == c}
        sets = {
            "train_src": set(official["train"]),
            "utl": set(official["test"]),
            "historical": prior,
        }
        if c == AD:
            sets["known"] = set(spl[0]["test"])
            sets["mixed"] = set(spl[1]["test"])
        else:
            sets["stl"] = {n for n in spl[3]["test"] if template_suffix(n) == "Amendment"}
            sets["mixed"] = {n for n in spl[5]["test"] if template_suffix(n) != "Short-Form"}
        universe = set.union(*sets.values())
        byid = {}
        with gzip.open(IN / c / "dataset.jsonl.gz", "rt", encoding="utf8") as f:
            for line in f:
                row = json.loads(line)
                if row["filename"] not in universe:
                    continue
                m = identity_scan(row, c)
                byid[m["id"]] = m
        ids = sorted(byid)
        dup = Groups(ids)
        templates = Groups(ids)
        seen = {}
        for i in ids:
            r = byid[i]
            for key in [("pdf", r["pdf_sha256"]), ("ocr", r["text_digest"])]:
                if key[1] and key in seen:
                    dup.join(i, seen[key])
                elif key[1]:
                    seen[key] = i
        X = HashingVectorizer(
            n_features=2**18, alternate_sign=False, ngram_range=(2, 3), dtype=np.float32, norm="l2"
        ).transform(byid[i]["text"] for i in ids)
        overlaps = triu(X @ X.T, k=1).tocoo()
        for u, v, s in zip(overlaps.row, overlaps.col, overlaps.data):
            if s >= 0.975 and min(byid[ids[u]]["count"], byid[ids[v]]["count"]) >= 0.92 * max(
                1, byid[ids[u]]["count"], byid[ids[v]]["count"]
            ):
                dup.join(ids[u], ids[v])
        train = [i for i in ids if byid[i]["name"] in sets["train_src"]]
        old = [i for i in ids if byid[i]["name"] in prior]
        if c == AD:
            for j, i in enumerate(ids):
                a = byid[i]["fp"]
                if len(a) < 4:
                    continue
                for k in ids[:j]:
                    b = byid[k]["fp"]
                    if len(b) >= 4 and score_fp(a, b) >= 0.68:
                        templates.join(i, k)
        for i, m in byid.items():
            m["duplicate_group"] = dup.root(i)
            m["template"] = (
                template_suffix(m["name"]) if c == REG else "layout-" + templates.root(i)
            )
            m["anchor_count"] = len(m["fp"])
        oldgroups = {dup.root(i) for i in old}
        train = [i for i in train if dup.root(i) not in oldgroups and byid[i]["pdf_sha256"]]
        basegroups = {dup.root(i) for i in train}
        train_templates = {byid[i]["template"] for i in train}
        allocated = by_quotas(
            train,
            byid,
            ["train", "acquisition", "calibration", "dev"],
            [0.50, 0.25, 0.10, 0.15],
            "split",
        )
        fitrefresh = by_quotas(
            [i for i, r in allocated.items() if r == "train"],
            byid,
            ["fit", "refresh"],
            [0.8, 0.2],
            "refresh",
        )
        allocated.update(fitrefresh)
        out = {}
        for i, m in byid.items():
            name = m["name"]
            role = allocated.get(i)
            tags = []
            reasons = []
            if not role:
                if dup.root(i) in oldgroups:
                    reasons.append("historical_document_or_duplicate")
                if dup.root(i) in basegroups:
                    reasons.append("development_document_or_duplicate")
                if not m["pdf_sha256"]:
                    reasons.append("missing_pdf")
                if not reasons:
                    if name in sets["utl"]:
                        if m["template"] in train_templates:
                            reasons.append("development_template_collision")
                        elif c == AD and m["anchor_count"] < 4:
                            reasons.append("insufficient_static_layout_landmarks")
                        elif (
                            c == AD
                            and max((score_fp(m["fp"], byid[k]["fp"]) for k in train), default=0)
                            >= 0.55
                        ):
                            reasons.append("ambiguous_development_template")
                        else:
                            tags.append("utl")
                    if c == AD and name in sets["known"] and m["template"] in train_templates:
                        tags.append("known")
                    if c == REG and name in sets["stl"]:
                        tags.append("stl")
                    if name in sets["mixed"] and (c == AD or m["template"] in train_templates):
                        tags.append("mixed")
                if tags:
                    role = "final"
            if c == AD:
                historical_template = any(m["template"] == byid[j]["template"] for j in old)
            else:
                historical_template = m["template"] in {byid[j]["template"] for j in old}
            out[i] = {k: v for k, v in m.items() if k not in ["text", "fp"]}
            out[i].update(
                role=role or "excluded",
                cohorts=tags,
                exclusion=reasons,
                historical_template=historical_template,
            )
        new.update(out)
        print(
            c,
            "roles",
            collections.Counter(q["role"] for q in out.values()),
            "final cohorts",
            collections.Counter(k for q in out.values() for k in q["cohorts"]),
            flush=True,
        )
    write(STORE / "registry.json", new)
    for c in [AD, REG]:
        with gzip.open(IN / c / "dataset.jsonl.gz", "rt", encoding="utf8") as f:
            for line in f:
                row = json.loads(line)
                i = digest(c + "\0" + row["filename"])[:24]
                if i in new and new[i]["role"] != "excluded":
                    write_representation(row, new[i])
    write(
        RES / "source_audit.json",
        {
            "datasets": {
                c: {
                    "raw_sha256": sha_file(IN / c / "dataset.jsonl.gz"),
                    "roles": dict(
                        collections.Counter(x["role"] for x in new.values() if x["corpus"] == c)
                    ),
                    "cohorts": dict(
                        collections.Counter(
                            a for x in new.values() if x["corpus"] == c for a in x["cohorts"]
                        )
                    ),
                }
                for c in (AD, REG)
            },
            "registry_sha256": sha_file(STORE / "registry.json"),
            "study_final_predictions_or_scores_read": False,
        },
    )


if __name__ == "__main__":
    main()
