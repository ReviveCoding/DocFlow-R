"""Prepare a fresh isolated work tree using the two earlier archives and two pinned datasets."""
import argparse,zipfile,hashlib,shutil
from pathlib import Path
here=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument("--original",type=Path,required=True)
p.add_argument("--previous-cpu",type=Path,required=True)
p.add_argument("--ad-source",type=Path)
p.add_argument("--registration-source",type=Path)
p.add_argument("--root",type=Path,default=here.parent)
a=p.parse_args()
def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if src.resolve()!=dst.resolve():shutil.copyfile(src,dst)
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
checks=[(a.original,"b7b869dea6e5033bb42fb576042eeec9c7af156ce70b2cdd58f3254a39143cef"),(a.previous_cpu,"e022011dc640630fec63a765e37842289c02607eed62a16ba99d4ebeea781398")]
for path,expected in checks:assert sha(path)==expected
root=a.root.resolve();work=root/"work"
copy(a.original,root/"input"/"DocFlow_R_Final_Execution_Evidence.zip")
with zipfile.ZipFile(a.original) as z:
    for k in ("src/data.py","src/fields.py","src/ocr_identity.py","src/statistics_report.py","src/vrdu/benchmark_utils.py","src/vrdu/match_utils.py","src/vrdu/__init__.py","store/registry.json","results/finish_freeze.json"):
        z.extract(k,work)
with zipfile.ZipFile(a.previous_cpu) as pzip:
    for k in ("audit.json","cpu_replay.json"):pzip.extract(k,work/"previous")
for c,source,digest in (("ad-buy-form",a.ad_source,"5fbf579a023e1068433f3115006da109145307cdd3e1b64346b92c959384ef36"),("registration-form",a.registration_source,"9dd5f711e34861bdf9a98e05415355b522439e8658fcef763ef8d9b6b50cdc49")):
    copy(here/"schema"/c/"meta.json",work/"inputs"/c/"meta.json")
    if source:
        assert sha(source)==digest
        copy(source,work/"inputs"/c/"dataset.jsonl.gz")
print("Ready",root)
