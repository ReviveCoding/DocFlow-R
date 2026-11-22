"""Enumerate public catalogue metadata only. Does not fetch PDFs, predictions or gold."""
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import urlencode
from datetime import datetime,timezone
from hashlib import sha256
from zipfile import ZipFile
from io import BytesIO,TextIOWrapper
import csv,json,re

HERE=Path(__file__).resolve().parent
def get(url,timeout=30):
    req=Request(url,headers={"User-Agent":"DocFlow-R academic research (public document metadata)"})
    with urlopen(req,timeout=timeout) as response:return response.read()
def walk(obj):
    if isinstance(obj,list):
        for v in obj:yield from walk(v)
    if isinstance(obj,dict):
        yield obj
        for v in obj.values():
            if isinstance(v,(dict,list)):yield from walk(v)
def canon(k):return re.sub("[^a-z0-9]","",str(k).lower())
def fara():
    url="https://efile.fara.gov/bulk/zip/FARA_All_RegistrantDocs.csv.zip"
    content=get(url);z=ZipFile(BytesIO(content))
    name=next(n for n in z.namelist() if n.lower().endswith(".csv"))
    h=sha256(content).hexdigest(); rows=[];cols=[];types=set()
    with TextIOWrapper(z.open(name),encoding="latin1",newline="") as hnd:
        for item in csv.DictReader(hnd):
            r={canon(k):v or "" for k,v in item.items() if k};cols=list(r) if not cols else cols
            kind=next((v for k,v in r.items() if k in ("documenttype","doctype")),"")
            if canon(kind)!="shortform":continue
            day=next((v for k,v in r.items() if k in ("documentdate","datedisplayed","datestamped","datefiled","dateofdocument","date")),"")
            if "2024" not in day:continue
            uri=next((v for v in r.values() if v.strip().lower().startswith("http") and ".pdf" in v.lower()),"")
            org=r.get("registrantname") or r.get("name") or "";num=r.get("registrationnumber") or r.get("registrantnumber")
            if not org or not uri:continue
            rows.append({"url":uri,"organization":sha256(canon(org).encode()).hexdigest()[:16],"number":num,"date":day})
    return {"source":url,"response_sha256":h,"columns":cols,"rows":rows}
def fcc():
    url="https://www.fcc.gov/search/api?"+urlencode({"q":"order","f":json.dumps([{"political_file_type":"PA"},{"source_service_code":"TV"},{"campaign_year":"2024"}],separators=(",",":")),"limit":"100","offset":"0"})
    content=get(url);r=json.loads(content);rows=[]
    for raw in walk(r):
        item={canon(k):v for k,v in raw.items()};fid=item.get("filemanagerid")
        name=str(item.get("filename") or item.get("fullyqualifiedfilename") or "")
        if not fid or not re.search(r"order|contract",name,re.I):continue
        rows.append({"file_manager_id":fid,"folder_id":item.get("folderid"),"station":item.get("entityid"),"file":name,"candidate_only":True})
    return {"source":url,"response_sha256":sha256(content).hexdigest(),"rows":rows}
def mirror():
    # Secondary public index; preserve the official file URL in each candidate record.
    base="https://regs.datadawn.org/fara/fara_registrant_docs.json?"
    q={"document_type":"Short-Form","date_stamped__endswith":"2024","_shape":"objects","_size":"100"}
    url=base+urlencode(q);content=get(url);r=json.loads(content);rows=[]
    for k in r.get("rows",[]):
        f={canon(a):v for a,v in k.items()};dt=next((str(v) for a,v in f.items() if a.startswith("date") and "2024" in str(v)),"")
        org=str(f.get("registrantname",""));uri=next((str(v) for v in f.values() if str(v).startswith("https://efile.fara.gov/docs/")),"")
        if canon(f.get("documenttype",""))=="shortform" and org and uri and dt:
            rows.append({"organization":sha256(canon(org).encode()).hexdigest()[:16],"url":uri,"date":dt})
    return {"source":url,"response_sha256":sha256(content).hexdigest(),"rows":rows,"page_only":True}
if __name__=="__main__":
    result={"utc":datetime.now(timezone.utc).isoformat(),"outcome_access":False}
    for name,fn in (("FARA",fara),("FCC",fcc),("FARA_public_index",mirror)):
        if name=="FARA_public_index" and result.get("FARA",{}).get("rows"):continue
        try:result[name]=fn()
        except Exception as e:result[name]={"error":type(e).__name__+": "+str(e)}
    p=HERE/"public_intake.json";p.write_text(json.dumps(result,ensure_ascii=False,separators=(",",":")),encoding="utf8")
    print({k:{"records":len(v.get("rows",[])),"status":v.get("error","ok"),"columns":v.get("columns")} for k,v in result.items() if isinstance(v,dict)})
