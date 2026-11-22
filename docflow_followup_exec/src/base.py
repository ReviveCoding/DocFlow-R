"""Project-local inputs and group splits. No final annotation reader is exposed."""
import os
import sys
import csv
import json
import time
import hashlib
import itertools
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = Path(os.environ.get("DOCFLOW_PRIOR_CPU",ROOT.parent/"docflow_cpu_validation")).resolve()
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
os.environ["DF_VALIDATE_WORK"]=str(OLD/"work")
os.environ["DF_VALIDATE_INPUT"]=str(OLD/"input")
sys.path.insert(0,str(OLD/"evidence"))
from common import AD,REG,ROW,SEEDS,REGISTRY,ARCHIVE,packed,frozen_pred,fit_gold,tune_gold,NAME_KEYS
from fields import match,weight,slots,heuristic,val,center,box_union
from row_assignment import RowScorer,regroup,signature,table
from template_route import landmarks,choose
import numpy as np

ROWS=list(csv.DictReader((ROOT/"design/development_folds.csv").open()))
ROWINFO={r["document_id"]:r for r in ROWS}
AD_FIT=sorted(i for i,r in ROWINFO.items() if r["role"]=="fit" and r["corpus"]==AD)
POOL=sorted(i for i,r in ROWINFO.items() if r["role"]=="acquisition")
REG_FIT=sorted(i for i,r in ROWINFO.items() if r["role"]=="fit" and r["corpus"]==REG)
SHORT=sorted(i for i,r in ROWINFO.items() if r["role"]=="short_tune")
FOLDS=(1,2,3,4)
def fold(i): return int(ROWINFO[i]["fold"])
def mid(mask): return "".join(map(str,sorted(mask)))
def group_ids(pool, mask): return [i for i in pool if fold(i) in mask]
def jread(p): return json.loads(Path(p).read_bytes())
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+"."+str(os.getpid())+".tmp");tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":")),encoding="utf8");tmp.replace(p)
def shafile(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
@lru_cache(maxsize=260)
def doc(i):
    if i in POOL: return jread(ROOT/"cache/acquisition"/(i+".ocr.json"))
    if i not in ROWINFO and REGISTRY.get(i,{}).get("role") not in ("dev","refresh","calibration"):
        if not (os.environ.get("DF_ARCHIVED_REPLAY")=="1" and (ROOT/"results/policy_freeze.json").is_file()
                and i in archived_ids()):raise ValueError("outside the logged and permitted cohort")
    return jread(OLD/"work/store/ocr"/(i+".json"))
@lru_cache(maxsize=1)
def archived_ids():
    c=jread(OLD/"evidence/cohorts.json")
    return set(c["fresh"][AD])|set(c["registration_holdout"]["Short-Form"])|{
        i for i,v in REGISTRY.items() if v["role"]=="final" and v["corpus"]==AD}
@lru_cache(maxsize=240)
def gold(i):
    if i in SHORT:return tune_gold(i)
    if i in POOL:raise ValueError("acquisition labels require field query")
    return fit_gold(i)
@lru_cache(maxsize=250)
def scorer(i):return RowScorer(gold(i))
@lru_cache(maxsize=400)
def basic(i):
    d=doc(i);return heuristic(d,slots(d))
def stream(path,rows):
    import gzip
    opener=gzip.open if str(path).endswith(".gz") else open
    with opener(path,"wt",encoding="utf8") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),ensure_ascii=False,allow_nan=False)+"\n")
def clock():return time.perf_counter()
