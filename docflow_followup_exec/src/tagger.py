from base import *
from scipy.sparse import load_npz,vstack
from sklearn.linear_model import SGDClassifier
from statistics import median
from cpu_table_reader import form_rows
from concurrent.futures import ProcessPoolExecutor

CLASSES=np.array(sorted(["O"]+[prefix+":"+k for k in ROW for prefix in ("B","I")]))
@lru_cache(maxsize=4)
def model(mask):
    with np.load(ROOT/"models"/("tagger_"+mask+".npz")) as f:return {k:f[k] for k in f}
def fit(mask):
    ids=group_ids(AD_FIT,tuple(map(int,mask)))
    p=ROOT/"models"/("tagger_"+mask+".npz")
    if not p.is_file():
        t=clock();base=ROOT/"cache/features"
        X=vstack([load_npz(base/(i+".npz")) for i in ids],format="csr")
        y=np.concatenate([np.load(base/(i+".npy")) for i in ids])
        m=SGDClassifier(loss="log_loss",alpha=.000018,max_iter=30,tol=.0003,random_state=17,average=True,n_jobs=1)
        m.fit(X,y,sample_weight=np.where(y=="O",.70,1.).astype(np.float32))
        np.savez_compressed(p,classes=m.classes_,coef=m.coef_.astype(np.float32),intercept=m.intercept_.astype(np.float32))
        save(ROOT/"results"/("tagger_"+mask+".json"),dict(documents=ids,tokens=len(y),wall_seconds=clock()-t,sha256=shafile(p),fit_folds=mask,seed=17))
    for i in AD_FIT+POOL:
        if str(fold(i)) in mask and len(mask)!=4:continue
        dest=ROOT/"cache/logits"/mask/(i+".npy");dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.is_file():continue
        x=load_npz(ROOT/"cache/features"/(i+".npz"));m=model(mask)
        logits=np.full((x.shape[0],len(CLASSES)),-30,dtype=np.float32)
        cols=[int(np.where(CLASSES==v)[0][0]) for v in m["classes"]]
        logits[:,cols]=np.asarray(x@m["coef"].T)+m["intercept"]
        np.save(dest,logits)
    return mask
def logits(mask,i):
    dest=ROOT/"cache/logits"/mask/(i+".npy")
    if dest.is_file():return np.load(dest)
    m=model(mask);x=load_npz(ROOT/"cache/features"/(i+".npz"));out=np.full((x.shape[0],len(CLASSES)),-30,dtype=np.float32)
    cols=np.searchsorted(CLASSES,m["classes"]);out[:,cols]=np.asarray(x@m["coef"].T)+m["intercept"]
    return out
def decode(i,values):
    d=doc(i);winners=values.argmax(axis=1);confs=1/(1+np.exp(-np.clip(values.max(axis=1),-40,40)))
    spans=[];current=None;n=0
    for page,words in enumerate(d["pages"]):
        current=None
        for j,w in enumerate(words):
            tag=CLASSES[winners[n]];conf=confs[n];n+=1
            if tag=="O":current=None;continue
            prefix,k=tag.split(":",1)
            if prefix!="I" or current is None or current[0]!=k or abs(center(w[1])[1]-center(words[j-1][1])[1])>=19:
                current=[k,page,[],[]];spans.append(current)
            current[2].append(j);current[3].append(float(conf))
    out=[]
    for k,p,ids,cs in spans:
        w=d["pages"][p]
        out.append((k,val(" ".join(w[j][0] for j in ids),box_union([w[j][1] for j in ids]),p,ids,sum(cs)/len(cs))))
    return form_rows(basic(i),out)
def cached_base(mask,i):
    p=ROOT/"cache/base"/mask/(i+".json")
    if p.exists():return jread(p)
    result=decode(i,logits(mask,i));save(p,result);return result
@lru_cache(maxsize=20)
def geometry(mask):
    ids=group_ids(AD_FIT,tuple(map(int,mask)));counts=defaultdict(list);refs=[]
    for i in ids:
        template=REGISTRY[i]["template"]
        refs.append(dict(id=i,template=template,landmarks=sorted(landmarks(doc(i)))))
        for row in gold(i)["rows"]:
            for a,b in itertools.permutations(row,2):
                if row[a]["page"]!=row[b]["page"]:continue
                dy=1000*(center(row[a]["box"])[1]-center(row[b]["box"])[1])
                for label in ("*",template):counts["|".join((label,a,b))].append(dy)
    offsets={k:dict(median=float(median(v)),n=len(v)) for k,v in counts.items() if len(v)>=10}
    return refs,offsets
def incoming(mask,i):
    refs,off=geometry(mask)
    return choose(landmarks(doc(i)),refs)[0],off
if __name__=="__main__":
    receipt=ROOT/"results/input_receipt.json"
    for _ in range(900):
        if receipt.is_file():break
        time.sleep(1)
    assert receipt.is_file()
    masks=[mid(x) for n in [3,2,1,4] for x in itertools.combinations(FOLDS,n)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for mask in pool.map(fit,masks):print("prepared",mask,flush=True)
