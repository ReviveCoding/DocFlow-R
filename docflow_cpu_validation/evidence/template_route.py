"""Apply training-layout offsets to incoming ad documents using only first-page OCR landmarks."""
from common import *
from row_assignment import regroup, signature, RowScorer
from data import ANCHORS,score_fp,norm
from run_study import source
from collections import Counter
import numpy as np
import time,re,datetime
def landmarks(doc):
    if not doc["pages"]:return set()
    out=set()
    for token,box,_ in doc["pages"][0]:
        word=re.sub("[^a-z]","",norm(token))
        if word in ANCHORS:
            x,y,X,Y=box
            out.add(f"{word}@{int((x+X)*.01)}:{int((y+Y)*.012)}")
    return out
def choose(fp,reference):
    if len(fp)<4:return "*",0.,None
    by={}
    for r in reference:
        sim=score_fp(fp,set(r["landmarks"]))
        by[r["template"]]=max(sim,by.get(r["template"],0))
    order=sorted(by,key=lambda k:(-by[k],k)); sim=by[order[0]]
    second=by[order[1]] if len(order)>1 else 0
    return (order[0] if sim>=.68 and sim-second>=.05 else "*"),sim,second
def seal():
    reference=[{"id":i,"template":m["template"],"landmarks":sorted(landmarks(document(i)))} for i,m in sorted(REGISTRY.items()) if m["role"]=="fit" and m["corpus"]==AD]
    dump(HERE/"landmarks.json",reference)
    dump(HERE/"routing_freeze.json",{"timestamp_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"sha256":{n:sha(HERE/n) for n in ("template_route.py","landmarks.json","parameters.json","freeze.json")},"decision":"Incoming OCR, compare with 80 fit fingerprints. Choose its most similar training template if Jaccard >=0.68 and lead over next template >=0.05; otherwise pooled offsets.","scope":"Additional exploratory deployability check. Chosen after main proposals were frozen. Uses no comparison outcomes to choose routes."})
def run():
    f=read(HERE/"routing_freeze.json"); assert all(sha(HERE/n)==h for n,h in f["sha256"].items())
    reference=read(HERE/"landmarks.json");params=read(HERE/"parameters.json")["row_offsets"]
    outfile=HERE/"ad_incoming_layout.jsonl"
    with outfile.open("w") as out:
        for stage in ("dev","score"):
            records=[json.loads(s) for s in (HERE/("ad-buy-form_"+stage+".jsonl")).read_text().splitlines()]
            per={}
            for r in records:per.setdefault(r["id"],{})[r["seed"]]=r
            for i,records_by_seed in per.items():
                first=next(iter(records_by_seed.values())); fresh=first["split"]=="fresh"
                routed,sim,second=choose(landmarks(document(i)),reference)
                meta_layout=REGISTRY.get(i,{}).get("template","unassigned")
                for seed,base in source(i,AD,fresh):
                    r=records_by_seed[seed]; match_cache=False
                    if routed=="*": score=r["scores"]["pooled_offsets"]; match_cache=True
                    elif routed==meta_layout:score=r["scores"]["layout_offsets"];match_cache=True
                    else:
                        g=fit_gold(i) if stage=="dev" else read(WORK/"store"/"secondary_score_labels"/(i+".json"))
                        pred=regroup(base,routed,params,"layout_offsets"); assert signature(pred)==signature(base)
                        score=RowScorer(g).score(pred)
                    row={"id":i,"split":r["split"],"seed":seed,"layout":routed,"jaccard":sim,"next":second,"from_cache":match_cache,"scores":{"baseline":r["scores"]["baseline"],"incoming":score,"pooled":r["scores"]["pooled_offsets"],"oracle_registry":r["scores"]["layout_offsets"]}}
                    out.write(json.dumps(row,separators=(",",":"))+"\n")
if __name__=="__main__":
    if sys.argv[1]=="seal":seal()
    else:run()
