"""Shared source integrity, CPU-only score dependency, and role access."""
from pathlib import Path
import os, sys, json, hashlib, types, functools, zipfile
HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("DF_VALIDATE_WORK", HERE.parent / "work")).resolve()
INPUT = Path(os.environ.get("DF_VALIDATE_INPUT", HERE.parent / "input")).resolve()
os.environ["DOCFLOW_ROOT"] = str(WORK)
os.environ["DF_INPUTS"] = str(WORK / "inputs")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
sys.path.insert(0, str(WORK / "src"))
def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",",":")), encoding="utf-8")
    tmp.replace(path)
try:
    import editdistance
except ImportError:
    # Exact unit-cost Levenshtein recurrence in bit-vector form for the original evaluator.
    @functools.lru_cache(140000)
    def distance(a, b):
        if not a: return len(b)
        if not b: return len(a)
        if len(a) > len(b): a, b = b, a
        char_mask = {}
        for j, c in enumerate(a):
            char_mask[c] = char_mask.get(c,0) | (1 << j)
        positive, negative, score = -1, 0, len(a)
        last = 1 << (len(a)-1)
        for c in b:
            eq = char_mask.get(c,0)
            mixed = eq | negative
            horiz = (((eq & positive) + positive) ^ positive) | eq
            plus = negative | ~(horiz | positive)
            minus = positive & horiz
            score += bool(plus & last) - bool(minus & last)
            plus = (plus << 1) | 1
            positive, negative = (minus << 1) | ~(mixed | plus), plus & mixed
        return score
    mod = types.ModuleType("editdistance")
    mod.eval = distance
    sys.modules["editdistance"] = mod
ARCHIVE = zipfile.ZipFile(INPUT / "DocFlow_R_Final_Execution_Evidence.zip")
def packed(n): return json.loads(ARCHIVE.read(n))
from data import AD, REG, ROW
REGISTRY = packed("store/registry.json")
ARM = "predicted_net_benefit"
SEEDS = (17,41,73)
NAME_KEYS = ("registrant_name","foreign_principle_name")
def frozen_pred(c, i, seed):
    return packed(f"results/predictions/{c}-{seed}-{ARM}/{i}.json")
def document(i): return read(WORK/"store"/"ocr"/(i+".json"))
def fit_gold(i):
    assert REGISTRY[i]["role"] in ("fit","dev","refresh","calibration")
    return read(WORK/"store"/"development_labels"/(i+".json"))
def tune_gold(i):
    assert i in read(HERE/"cohorts.json")["registration_tune"]
    return read(WORK/"store"/"tune_labels"/(i+".json"))
def scored_gold(i):
    receipt = read(HERE/"freeze.json")
    assert all(sha(HERE/n)==h for n,h in receipt["sha256"].items())
    return read(WORK/"store"/"secondary_score_labels"/(i+".json"))
