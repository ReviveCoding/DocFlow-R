"""Blind FARA input preparation and frozen inference, with no field ground truth."""
from pathlib import Path
from io import BytesIO,TextIOWrapper,StringIO
import csv,gzip,hashlib,json,os,re,subprocess,sys,time,unicodedata,zipfile
from datetime import datetime,timezone
from urllib.request import Request,urlopen
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
PRELIM=HERE/"prospective"
OUT=HERE/"prospective_natural";OUT.mkdir(exist_ok=True)
def dig(x):
    if isinstance(x,str):x=x.encode()
    return hashlib.sha256(x).hexdigest()
def canon(s):return re.sub("[^a-z0-9]","",unicodedata.normalize("NFC",s).casefold())
def fetch(url):
    with urlopen(Request(url,headers={"User-Agent":"DocFlow-R academic research (public FARA PDF)"}),timeout=20) as response:
        return response.read()
def write(name,obj):
    p=OUT/name;t=p.with_suffix(".tmp");t.write_text(json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False),encoding="utf8");t.replace(p)
def load(p):return json.loads(Path(p).read_bytes())
def metadata():
    pdf_dir=OUT/"pdfs";pdf_dir.mkdir(exist_ok=True)
    block=load(HERE/"exposure_refs.json");orgs=set(block["orgs"])
    src=fetch("https://efile.fara.gov/bulk/zip/FARA_All_RegistrantDocs.csv.zip");z=zipfile.ZipFile(BytesIO(src))
    data={};known_numbers=set();number_names=defaultdict(set)
    name=next(n for n in z.namelist() if n.lower().endswith(".csv"))
    with TextIOWrapper(z.open(name),encoding="latin1",newline="") as f:
        for item in csv.DictReader(f):
            a={canon(k):v or "" for k,v in item.items() if k}
            org=dig(canon(a.get("registrantname","")))[:16];num=a.get("registrationnumber","").strip()
            if org in orgs and num:known_numbers.add(num)
            if org and num:number_names[num].add(org)
            if canon(a.get("documenttype",""))!="shortform" or "2024" not in a.get("datestamped",""):continue
            url=a.get("url","").strip()
            if not url.startswith("https://efile.fara.gov/docs/") or not num:continue
            ident=dig("FARA|"+url)[:24];data[ident]={"id":ident,"url":url,"number":num,"org_hash":org,"date":a["datestamped"]}
    # Connect known aliases sharing a registration number; shared spelling joins numbers.
    changed=True;forbid=set(orgs)
    while changed:
        before=len(known_numbers)+len(forbid)
        for n,v in number_names.items():
            if n in known_numbers or forbid&v:known_numbers.add(n);forbid.update(v)
        changed=before!=len(known_numbers)+len(forbid)
    pool=[v for i,v in sorted(data.items()) if v["number"] not in known_numbers and v["org_hash"] not in forbid]
    # Register the complete eligible frame before selecting the preliminary one-document-per-org annotation queue.
    write("frame.json",{"source_sha256":dig(src),"rows_2024_distinct":len(data),"old_org_ids":len(orgs),"excluded_rows":len(data)-len(pool),"eligible":pool})
    frozen=load(PRELIM/"frame.json");assert {r["id"] for r in pool}=={r["id"] for r in frozen["eligible"]}, "Source frame changed"
    ordered=sorted(pool,key=lambda r:dig("DocFlow-prospective-FARA-2024|"+r["id"]))
    picked={};groups={}
    def rt(i):
        groups.setdefault(i,i)
        while groups[i]!=i:groups[i]=groups[groups[i]];i=groups[i]
        return i
    for n,names in number_names.items():
        nkey="n:"+n
        for k in sorted(names):groups[rt("o:"+k)]=rt(nkey)
    for row in ordered:
        group=rt("n:"+row["number"]);row["group"]=dig(group)[:16];picked.setdefault(group,row)
    representatives=list(picked.values());first={r["id"] for r in representatives}
    candidates=representatives+[r for r in ordered if r["id"] not in first]
    cached={r["id"]:r for r in load(PRELIM/"downloads.json") if r["status"]=="downloaded"}
    def get(r):
        f=pdf_dir/(r["id"]+".pdf")
        try:
            prior=PRELIM/"pdfs"/f.name
            if not f.exists() and prior.exists():
                import shutil
                try:os.link(prior,f)
                except OSError:shutil.copy2(prior,f)
            raw=f.read_bytes() if f.exists() else fetch(r["url"])
            if r["id"] in cached:assert dig(raw)==cached[r["id"]]["pdf_sha256"]
            if not raw.startswith(b"%PDF"):raise ValueError("non-PDF response")
            oid=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
            if oid in block["pdf_git_ids"]:return dict(r,status="previous PDF")
            if not f.exists():f.write_bytes(raw)
            return dict(r,status="downloaded",pdf_sha256=dig(raw),git_blob=oid)
        except Exception as e:return dict(r,status="download_failed",error=repr(e))
    with ThreadPoolExecutor(max_workers=3) as ex:downloaded=list(ex.map(get,candidates))
    write("downloads.json",downloaded);print("FRAME",len(data),len(pool),len(candidates),Counter(r["status"] for r in downloaded),flush=True)
def infer():
    # Apply the same frozen reader to every document. A document with no text still produces a blank prediction.
    sys.path.insert(0,str(PROJECT/"src"));sys.path.insert(0,str(HERE))
    import fitz
    from data import REG
    from fields import slots,heuristic
    from serving_policy import augment,template
    from sklearn.feature_extraction.text import HashingVectorizer
    import numpy as np
    from scipy.sparse import vstack
    block=load(HERE/"exposure_refs.json");rows=load(OUT/"downloads.json")
    binary=PROJECT/"tools/ocr/Library/bin/tesseract.exe"
    if not binary.exists():
        import shutil
        binary=Path(shutil.which("tesseract") or str(binary))
    env=dict(os.environ,OMP_THREAD_LIMIT="1");env["PATH"]=str(binary.parent)+os.pathsep+env.get("PATH","")
    lang=next((PROJECT/"tools/ocr").rglob("eng.traineddata"),None)
    if lang:env["TESSDATA_PREFIX"]=str(lang.parent)
    vec=HashingVectorizer(n_features=2**18,alternate_sign=False,ngram_range=(2,3),dtype=np.float32,norm="l2")
    prior_file=PROJECT/"inputs/registration-form/dataset.jsonl.gz"
    prior=[];counts=[]
    with gzip.open(prior_file,"rt",encoding="utf8") as f:
        for line in f:
            obj=json.loads(line);t=[x["text"].strip() for pg in obj["ocr"]["pages"] for x in pg.get("tokens",[]) if x.get("text","").strip()]
            prior.append(" ".join(t).casefold());counts.append(len(t))
    X=vec.transform(prior);oldn=np.array(counts);nx=[];nt=[];seen=set();results=[];assigned=[]
    cached={r["id"]:r for r in load(PRELIM/"predictions_private.json") if r["status"]=="predicted"};reused=0
    for r in rows:
        if r["status"]!="downloaded":continue
        if r["pdf_sha256"] in seen:results.append(dict(id=r["id"],status="within-pdf-duplicate"));continue
        seen.add(r["pdf_sha256"])
        try:
            pages=[];readers=[];allwords=[]
            with fitz.open(OUT/"pdfs"/(r["id"]+".pdf")) as pdf:
                for pg in pdf:
                    bound=pg.rect;ww=pg.get_text("words",sort=True)
                    native=[(w[4],w[0],w[1],w[2],w[3]) for w in ww if str(w[4]).strip()]
                    if len(native)>=20:
                        inp=native;width=bound.width;height=bound.height;readers.append("pymupdf_words")
                    else:
                        pix=pg.get_pixmap(dpi=144,alpha=False)
                        rec=subprocess.run([str(binary),"stdin","stdout","-l","eng","--psm","6","-c","tessedit_create_tsv=1"],input=pix.tobytes("png"),capture_output=True,timeout=20,env=env)
                        if rec.returncode:raise RuntimeError("OCR code "+str(rec.returncode))
                        inp=[]
                        rawtsv=rec.stdout.decode("utf-8-sig","replace");head=rawtsv.find("level\tpage_num\t");
                        if head<0:raise ValueError("Tesseract failed to supply a TSV header")
                        for w in csv.DictReader(StringIO(rawtsv[head:]),delimiter="\t"):
                            if w["level"]=="5" and w["text"].strip():
                                x,y,b,h=[float(w[a]) for a in ("left","top","width","height")];inp.append((w["text"],x,y,x+b,y+h))
                        width=pix.width;height=pix.height;readers.append("tesseract_eng_psm6_144dpi")
                    words=[[t,[max(0,min(1000,round(1000*s/d))) for s,d in zip((x,y,X2,Y2),(width,height,width,height))],[]] for t,x,y,X2,Y2 in inp]
                    pages.append(words);allwords.extend(w[0] for w in words)
            text=" ".join(allwords).casefold();v=vec.transform([text]);cnt=len(allwords)
            sim=(X@v.T).toarray().ravel();near=(sim>=.975)&(np.minimum(oldn,cnt)>=.92*np.maximum(1,np.maximum(oldn,cnt)))
            if near.any() or (nx and np.any(((vstack(nx)@v.T).toarray().ravel()>=.975)&(np.minimum(nt,cnt)>=.92*np.maximum(1,np.maximum(nt,cnt))))):
                results.append(dict(id=r["id"],status="near-duplicate"));continue
            nx.append(v);nt.append(cnt);d={"id":r["id"],"corpus":REG,"pages":pages}
            if r["id"] in cached:
                row=cached[r["id"]];assert row["ocr_sha256"]==dig(json.dumps(d,separators=(",",":"))) and row["group"]==r["group"]
                results.append(row);assigned.append(dict(id=r["id"],url=r["url"],group=r["group"],pdf_sha256=r["pdf_sha256"]));reused+=1;continue
            q=heuristic(d,slots(d));a=augment(d,q,False);b=augment(d,q,True);key="-1:foreign_principle_name"
            results.append(dict(id=r["id"],group=r["group"],status="predicted",form=template(pages[0]) if pages else "other",pages=len(pages),words=cnt,readers=readers,ocr_sha256=dig(json.dumps(d,separators=(",",":"))),control=a.get(key),method=b.get(key)))
            assigned.append(dict(id=r["id"],url=r["url"],group=r["group"],pdf_sha256=r["pdf_sha256"]))
        except Exception as e:results.append(dict(id=r["id"],status="failed",error=repr(e)))
    write("predictions_private.json",results);write("blinded_queue.json",assigned)
    write("unlabeled_receipt.json",{"date":datetime.now(timezone.utc).isoformat(),"source":"official FARA 2024 Short Form","scope":"complete frozen document frame, includes all eligible submissions before deduplication","initial_predictions_reused":reused,"source_sha256":dig(Path(__file__).read_bytes()),"row_status":dict(Counter(r["status"] for r in results)),"forms":dict(Counter(r.get("form") for r in results if "form" in r)),"reader_pages":dict(Counter(t for r in results for t in r.get("readers",[]))),"predictions_sha256":dig((OUT/"predictions_private.json").read_bytes()),"queue_sha256":dig((OUT/"blinded_queue.json").read_bytes()),"comparison_scores":None,"fitz":fitz.VersionBind,"previous_vrdu_ocrs":len(prior)})
    print("BLIND",len(assigned),flush=True)
if __name__=="__main__":
    if not (OUT/"downloads.json").exists():metadata()
    if not (OUT/"unlabeled_receipt.json").exists():infer()
