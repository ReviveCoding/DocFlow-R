"""Rebuild the design folds from R3 and CPU evidence. No final labels are read."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

AD = "ad-buy-form"
REG = "registration-form"
SALT = "DocFlow-R-followup-design-20261122-v1"
R3_HASH = "b7b869dea6e5033bb42fb576042eeec9c7af156ce70b2cdd58f3254a39143cef"
CPU_HASH = "1b8791d96a37fd803aa1ffde02a87c94170a7de1676308e07592680d21b66e5a"
NAMES = ("foreign_principle_name", "registrant_name")


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def components(rows):
    parent = {row["document_id"]: row["document_id"] for row in rows}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    previous = {}
    for row in rows:
        for column in ("split_key", "r3_duplicate_group", "all_source_duplicate_group"):
            value = row[column]
            if value:
                key = column, value
                other = previous.setdefault(key, row["document_id"])
                parent[root(row["document_id"])] = root(other)
    groups = defaultdict(list)
    for row in rows:
        groups[root(row["document_id"])].append(row)
    for group in groups.values():
        ident = digest(SALT + "|" + "|".join(sorted(x["document_id"] for x in group)))[:16]
        for row in group:
            row["component"] = ident
    return sorted(groups.values(), key=lambda g: g[0]["component"])


def allocate(groups):
    counts = [[0, 0, 0] for _ in range(4)]
    def fit_n(g):
        return sum(r["role"] == "fit" for r in g)
    for group in sorted(groups, key=lambda g: (-fit_n(g), -len(g), g[0]["component"])):
        nfit = fit_n(group)
        if nfit:
            target = min(range(4), key=lambda j: (counts[j][0], counts[j][1], counts[j][2], j))
        else:
            target = min(range(4), key=lambda j: (counts[j][1], counts[j][0], counts[j][2], j))
        counts[target][0] += nfit
        counts[target][1] += len(group) - nfit
        counts[target][2] += 1
        for row in group:
            row["fold"] = str(target + 1)


def save_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_presence(ids, tune_dir, presence):
    if tune_dir:
        rows = []
        for i in sorted(ids):
            path = tune_dir / (i + ".json")
            gold = json.loads(path.read_bytes())["single"]
            rows.append(dict(document_id=i, **{k:int(bool(gold.get(k))) for k in NAMES},
                             source_sha256=file_hash(path)))
    else:
        if not presence:
            raise ValueError("Provide --tune-dir or --presence")
        with presence.open(encoding="utf-8", newline="") as src:
            rows = list(csv.DictReader(src))
    if len(rows) != len(ids) or {r["document_id"] for r in rows} != set(ids):
        raise ValueError("Presence manifest does not match the registered twelve development documents")
    return sorted(rows, key=lambda r:r["document_id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("r3", "cpu", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    choices = parser.add_mutually_exclusive_group(required=True)
    choices.add_argument("--tune-dir", type=Path)
    choices.add_argument("--presence", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if file_hash(args.r3) != R3_HASH or file_hash(args.cpu) != CPU_HASH:
        raise ValueError("Source archive digest mismatch")
    hashes = {}
    with ZipFile(args.r3) as r3, ZipFile(args.cpu) as cpu:
        registry = json.loads(r3.read("store/registry.json"))
        cohorts = json.loads(cpu.read("evidence/cohorts.json"))
        for label, archive, paths in [
            ("R3", r3, ("store/registry.json", "src/fields.py", "src/data.py", "src/statistics_report.py",
                        "src/vrdu/evaluate.py", "src/network.py", "results/finish_freeze.json")),
            ("CPU", cpu, ("evidence/cohorts.json","evidence/parameters.json","evidence/routing_freeze.json",
                          "evidence/name_spans.py","evidence/row_assignment.py","evidence/cpu_table_reader.py",
                          "evidence/cpu_table_weights.npz","evidence/template_route.py"))]:
            for path in paths:
                hashes[label + "/" + path] = hashlib.sha256(archive.read(path)).hexdigest()
        historical = {}
        for corpus in (AD, REG):
            seen_folds = defaultdict(set)
            for fold in range(3):
                prefix = f"results/predictions/{corpus}-17-oof{fold}/"
                for name in r3.namelist():
                    if name.startswith(prefix) and name.endswith(".json"):
                        i = Path(name).stem
                        if registry[i]["role"] != "fit":
                            raise ValueError("Unexpected historical OOF membership")
                        seen_folds[registry[i]["template"]].add(fold)
            shared = {key for key, folds in seen_folds.items() if len(folds) > 1}
            historical[corpus] = dict(templates=len(seen_folds), shared_templates=len(shared),
                documents_on_shared_templates=sum(v["corpus"]==corpus and v["role"]=="fit" and
                                                  v["template"] in shared for v in registry.values()))
    rows = []
    for i, record in sorted(registry.items()):
        corpus, role = record["corpus"], record["role"]
        if (corpus, role) not in {(AD,"fit"),(AD,"acquisition"),(REG,"fit")}:
            continue
        rows.append(dict(corpus=corpus, role=role, document_id=i,
                         split_key=record["template"] if corpus==AD else cohorts["org"][i],
                         template=record["template"], r3_duplicate_group=record["duplicate_group"],
                         all_source_duplicate_group=cohorts["group"][i]))
    tune = sorted(cohorts["registration_tune"])
    for i in tune:
        if i in registry:
            raise ValueError("Unexpected Short Form calibration source")
        rows.append(dict(corpus=REG, role="short_tune", document_id=i,
                         split_key=cohorts["org"][i], template="Short-Form",
                         r3_duplicate_group="", all_source_duplicate_group=cohorts["group"][i]))
    for corpus in (AD, REG):
        all_groups = components([x for x in rows if x["corpus"]==corpus])
        allocate([[x for x in g if x["role"] != "short_tune"] for g in all_groups
                  if any(x["role"] != "short_tune" for x in g)])
    short_rows = sorted((r for r in rows if r["role"]=="short_tune"), key=lambda x:x["component"])
    if len({r["component"] for r in short_rows}) != 12:
        raise ValueError("Short Form groups are not distinct")
    exclusions = {}
    for j, row in enumerate(short_rows, 1):
        row["fold"] = f"LOO-{j:02d}"
        exclusions[row["document_id"]] = sorted(
            r["document_id"] for r in rows if r["role"]=="fit" and r["corpus"]==REG
            and r["component"] == row["component"])
    rows.sort(key=lambda r:(r["corpus"], r["role"], r["document_id"]))
    keys = ["corpus","role","document_id","split_key","template","r3_duplicate_group",
            "all_source_duplicate_group","component","fold"]
    save_csv(args.out / "development_folds.csv", rows, keys)
    presence = read_presence(tune, args.tune_dir, args.presence)
    save_csv(args.out / "short_form_development_presence.csv", presence, ["document_id",*NAMES,"source_sha256"])
    summary = {"version":"1.0", "fold_salt":SALT, "source_sha256":{"R3":R3_HASH,"CPU":CPU_HASH},
               "pinned_members":hashes,"historical_seed17_oof":historical,
               "short_loo_exclude_from_auxiliary_fit":exclusions,
               "short_tune_present":{k:sum(int(row[k]) for row in presence) for k in NAMES},
               "groups_and_folds":{}}
    for corpus, role in sorted({(x["corpus"],x["role"]) for x in rows}):
        data = [x for x in rows if x["corpus"]==corpus and x["role"]==role]
        summary["groups_and_folds"][corpus + "/" + role] = {
            "documents":len(data), "split_keys":len({x["split_key"] for x in data}),
            "templates":len({x["template"] for x in data}), "components":len({x["component"] for x in data}),
            "fold_counts":dict(sorted(Counter(x["fold"] for x in data).items()))}
    lookup = {r["split_key"] for r in rows if r["corpus"]==AD and r["role"]=="fit"}
    summary["acquisition_documents_sharing_fit_layout"] = sum(
        r["corpus"]==AD and r["role"]=="acquisition" and r["split_key"] in lookup for r in rows)
    (args.out/"design_metadata.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
