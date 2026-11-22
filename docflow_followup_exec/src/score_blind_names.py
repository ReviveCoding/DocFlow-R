"""Score independently sealed annotations for the frozen 2024 frame. Never opens old final labels."""
import argparse,csv,json,hashlib,io,os
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
from datetime import datetime
from base import ROOT,REG,match,shafile
from analyze import boot
FIELD="foreign_principle_name"
def load_sheet(p,expected,partial=False):
    with p.open(encoding="utf-8-sig",newline="") as f:raw=list(csv.DictReader(f))
    vals={};people=set()
    for r in raw:
        if r.get("field")!=FIELD:continue
        i=r["document_id"]
        if i not in expected or i in vals:raise ValueError("unexpected or duplicate document ID: "+i)
        st=r["state"].strip()
        if not st and partial:continue
        if st not in ("present","absent","unreadable"):raise ValueError("missing or unknown presence state: "+i)
        people.add(r["annotator_id"].strip())
        if not r["annotator_id"].strip():raise ValueError("rater id missing: "+i)
        v=json.loads(r["verbatim_values_json"] or "[]")
        if not isinstance(v,list) or not all(isinstance(t,str) and t.strip() for t in v) or (st=="present")!=bool(v):raise ValueError("verbatim value and state disagree: "+i)
        if st=="present" and (not r["question_and_page"] or not r["normalized_boxes_json"]):raise ValueError("missing source evidence: "+i)
        if st=="present":
            boxes=json.loads(r["normalized_boxes_json"])
            if not boxes or any(len(b)!=4 or not(0<=b[0]<=b[2]<=1 and 0<=b[1]<=b[3]<=1) for b in boxes):raise ValueError("invalid evidence boxes: "+i)
        t0=datetime.fromisoformat(r["started_at"]);t1=datetime.fromisoformat(r["finished_at"])
        if t0.tzinfo is None or t1.tzinfo is None or t1<t0 or float(r["elapsed_seconds"])<0:raise ValueError("invalid timing: "+i)
        vals[i]=(st,tuple(" ".join(t.strip().split()) for t in v))
    if not partial and set(vals)!=expected:raise ValueError("annotation coverage differs from sealed roster")
    return vals,people
def decide(a,b,c):
    mismatch={i for i in a if a[i]!=b[i]}
    if set(c)!=mismatch:raise ValueError("adjudication must cover exactly the disagreements")
    return {i:c[i] if i in mismatch else v for i,v in a.items()},mismatch
def main():
    parser=argparse.ArgumentParser();parser.add_argument("--a",required=True,type=Path);parser.add_argument("--b",required=True,type=Path);parser.add_argument("--adjudication",type=Path);parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    with ZipFile(ROOT/"device/natural.zip") as z:
        p="prospective_natural/";jsonb=z.read(p+"predictions_private.json");receipt=json.loads(z.read(p+"unlabeled_receipt.json"))
        assert hashlib.sha256(jsonb).hexdigest()==receipt["predictions_sha256"]
        pred={r["id"]:r for r in json.loads(jsonb) if r["status"]=="predicted"}
        roster=json.loads(z.read(p+"blinded_queue.json"));assert set(pred)=={r["id"] for r in roster}
    with ZipFile(ROOT/"device/exposure.zip") as z:
        ex=json.loads(z.read("exposure_components.json"))
    allowed=set(ex["natural_representatives"]);assert allowed<=set(pred)
    pred={i:r for i,r in pred.items() if i in allowed}
    ids=set(pred)
    inputs={"exposure_graph":shafile(ROOT/"device/exposure.zip"),"seal":shafile(ROOT/"results/policy_freeze.json"),"frozen_predictions":receipt["predictions_sha256"],"a":shafile(args.a),"b":shafile(args.b),"adjudication":shafile(args.adjudication) if args.adjudication else None}
    if args.output.exists():
        previous=json.loads(args.output.read_bytes())
        if previous["input_hashes"]!=inputs:raise ValueError("output belongs to other source files")
        print("Existing scored receipt",shafile(args.output));return
    a,ap=load_sheet(args.a,ids);b,bp=load_sheet(args.b,ids)
    if ap&bp:raise ValueError("A and B rater identities overlap")
    c,cp=load_sheet(args.adjudication,ids,partial=True) if args.adjudication else ({},set())
    if (ap|bp)&cp:raise ValueError("adjudication and independent-rater identities overlap")
    gold,disagree=decide(a,b,c);rows=[];states=Counter()
    for i,q in sorted(gold.items()):
        state,value=q;states[state]+=1
        if state=="unreadable":continue
        result=[]
        for arm in ("control","method"):
            txt=(pred[i].get(arm) or {}).get("text","");tp=int(bool(value) and bool(txt) and match(FIELD,txt,[{"text":t} for t in value],REG))
            result.extend([tp,int(bool(txt))-tp,int(bool(value))-tp])
        rows.append((i,pred[i]["group"],result))
    if not rows:raise ValueError("no readable outcome")
    stat,_=boot(rows,"f1")
    pair={"input_hashes":inputs,"frozen_documents":len(pred),"states":dict(states),"independent_rater_agreement":(len(gold)-len(disagree))/len(gold),"adjudicated":len(disagree),"result":stat,
          "scorable_documents":len(rows),"scored_id_cluster_confusions":rows}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.output.with_name(args.output.name+"."+str(os.getpid())+".tmp")
    with tmp.open("x",encoding="utf8") as f:json.dump(pair,f,allow_nan=False);f.flush();os.fsync(f.fileno())
    try:os.link(tmp,args.output)
    finally:tmp.unlink(missing_ok=True)
    print("Score receipt",shafile(args.output))
if __name__=="__main__":main()
