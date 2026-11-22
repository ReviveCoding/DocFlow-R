"""Build transitive OCR duplicate components for the 2024 source frame, without opening gold."""
from pathlib import Path
import ast,csv,gzip,hashlib,json,os,sys,time,subprocess
from io import StringIO
from collections import Counter,defaultdict
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
def dig(b):return hashlib.sha256(b if isinstance(b,bytes) else b.encode()).hexdigest()
def main():
    output=HERE/"exposure_components.json"
    if output.exists():return
    import fitz,numpy as np
    from sklearn.feature_extraction.text import HashingVectorizer
    frame=HERE/"prospective_natural";prior=PROJECT/"inputs/registration-form/dataset.jsonl.gz"
    rows=json.loads((frame/"downloads.json").read_bytes())
    # Render exactly the already-frozen PDF-to-OCR code; no prediction or truth routine is called.
    code=(HERE/"natural_registration.py").read_text(encoding="utf-8-sig")
    tree=ast.parse(code)
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="infer")
    loop=next(n for n in function.body if isinstance(n,ast.For) and isinstance(n.iter,ast.Name) and n.iter.id=="rows")
    body=next(n for n in loop.body if isinstance(n,ast.Try)).body
    stop=next(k for k,n in enumerate(body) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=="text")
    material=ast.parse("def read_public(r):\n    pass\n");material.body[0].body=body[:stop]+ast.parse("return pages, allwords, readers").body
    ast.fix_missing_locations(material);binary=PROJECT/"tools/ocr/Library/bin/tesseract.exe";env=dict(os.environ,OMP_THREAD_LIMIT="1");env["PATH"]=str(binary.parent)+os.pathsep+env.get("PATH","")
    lang=next((PROJECT/"tools/ocr").rglob("eng.traineddata"),None)
    if lang:env["TESSDATA_PREFIX"]=str(lang.parent)
    ns=dict(OUT=frame,fitz=fitz,subprocess=subprocess,csv=csv,StringIO=StringIO,binary=binary,env=env)
    exec(compile(material,"registered_pdf_reader",mode="exec"),ns)
    v=HashingVectorizer(n_features=2**18,alternate_sign=False,ngram_range=(2,3),dtype=np.float32,norm="l2")
    old=[];oldn=[];old_hash=[]
    with gzip.open(prior,"rt",encoding="utf8") as f:
        for q in f:
            r=json.loads(q);tokens=[t["text"].strip() for pg in r["ocr"]["pages"] for t in pg.get("tokens",[]) if t.get("text","").strip()]
            s=" ".join(tokens).casefold();old.append(s);oldn.append(len(tokens));old_hash.append(dig(s))
    preds={r["id"]:r for r in json.loads((frame/"predictions_private.json").read_bytes()) if r["status"]=="predicted"}
    xx=[];nn=[];ss=[];keys=[];rechecked=0
    for r in rows:
        if r["status"]!="downloaded":raise ValueError("Missing source "+r["id"])
        p=(frame/"pdfs"/(r["id"]+".pdf"));assert dig(p.read_bytes())==r["pdf_sha256"]
        pages,words,readers=ns["read_public"](r)
        if r["id"] in preds:
            ref=preds[r["id"]];d={"id":r["id"],"corpus":"registration-form","pages":pages}
            assert dig(json.dumps(d,separators=(",",":")))==ref["ocr_sha256"] and readers==ref["readers"]
            rechecked+=1
        text=" ".join(words).casefold();xx.append(text);nn.append(len(words));ss.append(dig(text));keys.append(r["id"])
    X=v.transform(xx);O=v.transform(old);N=np.array(nn);ON=np.array(oldn)
    def close(mat,l,r):
        sim=mat.toarray();ratio=np.minimum(l[:,None],r[None,:])/np.maximum(1,np.maximum(l[:,None],r[None,:]));return (sim>=.975)&(ratio>=.92),sim,ratio
    against,osim,orat=close(X@O.T,N,ON)
    within,wsim,wrat=close(X@X.T,N,N)
    uf=list(range(len(nn)))
    def node(i):
        while uf[i]!=i:uf[i]=uf[uf[i]];i=uf[i]
        return i
    def join(i,j):uf[node(j)]=node(i)
    edges=[];earlier=[]
    for i,j in zip(*np.nonzero(np.triu(within,k=1))):
        join(int(i),int(j));edges.append([keys[i],keys[j],float(wsim[i,j]),float(wrat[i,j])])
    for i,j in zip(*np.nonzero(against)):
        earlier.append([keys[i],int(j),old_hash[j],float(osim[i,j]),float(orat[i,j])])
    comps=defaultdict(list)
    for i in range(len(nn)):comps[node(i)].append(i)
    keep=[];ban=[];rep=[]
    for ids in comps.values():
        if any(against[i].any() for i in ids):
            ban.extend(keys[i] for i in ids);continue
        h=min(ids);keep.append(keys[h]);rep.extend(keys[i] for i in ids if i!=h)
    if not set(keep)<=set(preds):raise RuntimeError("Component representative needs frozen prediction")
    details={"source_ocr_sha256":{k:s for k,s in zip(keys,ss)},"old_text_docs":len(old),"new_docs":len(keys),"old_source_sha256":dig(prior.read_bytes()),
      "frozen_prediction_ocr_reproduced":rechecked,"component_count":len(comps),"components":[[keys[i] for i in x] for x in comps.values()],
      "direct_old_edges":earlier,"direct_new_edges":edges,"old_linked_documents":ban,"within_component_duplicates":rep,"natural_representatives":keep,
      "eligible_orgs":len({r["group"] for r in rows if r["id"] in set(keep)}),"initial_predicted_removed_transitively":sorted(set(preds)-set(keep)),
      "thresholds":{"cosine":.975,"word_count_ratio":.92},"predictions_or_field_labels_used_for_selection":False}
    tmp=output.with_suffix(".tmp");tmp.write_text(json.dumps(details,separators=(",",":")),encoding="utf8");tmp.replace(output)
    print("Exposure graph",len(keep),details["eligible_orgs"],len(ban),len(rep),len(set(preds)-set(keep)),flush=True)
if __name__=="__main__":
    if "--after-measurements" in sys.argv:
        while not (HERE/"r3_live_audit.json").is_file():time.sleep(10)
    main()
    from device_evidence import pack
    pack("exposure")
