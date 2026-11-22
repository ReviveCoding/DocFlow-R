from base import *
import re,gzip
from scipy import sparse
from cpu_table_reader import matrix,labels
from data import digest,flatten_gold
from prepare import material

def prepare():
    start=clock()
    folder=ROOT/"cache/acquisition";folder.mkdir(exist_ok=True)
    need={REGISTRY[i]["name"]:i for i in POOL}
    p=OLD/"work/inputs"/AD/"dataset.jsonl.gz"
    with gzip.open(p,"rt",encoding="utf8") as f:
        for line in f:
            m=re.search(r'"filename"\s*:\s*"([^"]+)"',line)
            if not m or m[1] not in need: continue
            i=need.pop(m[1]);r=json.loads(line);pages=material(r,AD)
            save(folder/(i+".ocr.json"),{"id":i,"corpus":AD,"pages":pages})
            g=flatten_gold(r["annotations"],pages)
            # The oracle reveals just the requested field's token BIO map and presence.
            # Row IDs and row linkage are never returned to the learner.
            bykey={k:[] for k in ROW}
            for row in g["rows"]:
                for k,v in row.items():
                    if k in bykey:bykey[k].append({"page":v["page"],"words":v["words"]})
            save(folder/(i+".oracle.json"),bykey)
    assert not need
    folder=ROOT/"cache/features";folder.mkdir(exist_ok=True)
    for i in AD_FIT+POOL:
        op=folder/(i+".npz")
        if op.exists():continue
        X,pos=matrix(doc(i));sparse.save_npz(op,X.astype(np.float32),compressed=True)
        if i in AD_FIT:
            tags=labels(gold(i));np.save(folder/(i+".npy"),np.array([tags.get(q,"O") for q in pos]))
    save(ROOT/"results/input_receipt.json",dict(ad_fit=len(AD_FIT),acquisition=len(POOL),short_tune=len(SHORT),registration_fit=len(REG_FIT),input_sha256=shafile(p),wall_seconds=clock()-start,device="CPU"))
if __name__=="__main__":prepare()
