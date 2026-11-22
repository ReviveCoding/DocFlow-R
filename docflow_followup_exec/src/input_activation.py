"""Read only the OCR of already-frozen arrivals. Count which registered name rules actually fired."""
from pathlib import Path
import csv,io,json,os,sys,hashlib,subprocess
from collections import Counter
import fitz
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(HERE),str(ROOT/"src")]
from serving_policy import K,PARAM,candidates,blank_supported,stopped
def read_first(f,reader):
    with fitz.open(f) as pdf:
        pg=pdf[0]
        if reader=="pymupdf_words":
            wi,he=pg.rect.width,pg.rect.height
            inp=[(w[4],w[0],w[1],w[2],w[3]) for w in pg.get_text("words",sort=True) if str(w[4]).strip()]
        else:
            binary=ROOT/"tools/ocr/Library/bin/tesseract.exe";env=dict(os.environ,OMP_THREAD_LIMIT="1")
            env["PATH"]=str(binary.parent)+os.pathsep+env.get("PATH","")
            eng=next((ROOT/"tools/ocr").rglob("eng.traineddata"));env["TESSDATA_PREFIX"]=str(eng.parent)
            pix=pg.get_pixmap(dpi=144,alpha=False);wi,he=pix.width,pix.height
            rec=subprocess.run([str(binary),"stdin","stdout","-l","eng","--psm","6","-c","tessedit_create_tsv=1"],input=pix.tobytes("png"),capture_output=True,env=env,check=True,timeout=25)
            tsv=rec.stdout.decode("utf-8-sig","replace");start=tsv.index("level\tpage_num\t");inp=[]
            for w in csv.DictReader(io.StringIO(tsv[start:]),delimiter="\t"):
                if w["level"]!="5" or not w["text"].strip():continue
                x,y,b,h=[float(w[a]) for a in ("left","top","width","height")];inp.append((w["text"],x,y,x+b,y+h))
        return [[t,[max(0,min(1000,round(1000*s/d))) for s,d in zip((x,y,x1,y1),(wi,he,wi,he))],[]] for t,x,y,x1,y1 in inp]
def dig(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=="__main__":
    form=HERE/"prospective_natural";cache=form/"predictions_private.json";plans=json.loads(cache.read_bytes());out=[]
    for r in plans:
        if r["status"]!="predicted":continue
        i=r["id"];w=read_first(form/"pdfs"/(i+".pdf"),r["readers"][0]);d={"pages":[w],"id":i}
        typ,opts=candidates(d);v=opts.get(K,{}).get(PARAM["short_tag"]);blank=blank_supported(d,typ,opts,v)
        ended=stopped(d,v,PARAM["gap"]) if v else None
        assert typ==r["form"]
        if v and not blank:assert ended==r["method"]
        out.append({"id":i,"group":r["group"],"recognized":typ,"target_family_available":v is not None,"blank_rule":bool(blank),"stopped_shorter":bool(v and v!=ended),"output_equal":r["control"]==r["method"],"both_nonempty":bool(r["control"] and r["method"] and r["control"]["text"] and r["method"]["text"])})
    keys=("target_family_available","blank_rule","stopped_shorter","output_equal","both_nonempty")
    result={"prediction_cache_sha256":dig(cache),"source_sha256":dig(Path(__file__)),"reader_first_page":True,"labels_read":0,"docs":len(out),"counts":{k:sum(int(q[k]) for q in out) for k in keys},"rows":out}
    tgt=HERE/"input_activation.json";tmp=tgt.with_suffix(".tmp");tmp.write_text(json.dumps(result),encoding="utf8");tmp.replace(tgt)
    print(result["counts"],flush=True)
