"""Read-only failure analysis after model and policy freeze, on already scored cohorts."""
from common import *
from name_spans import candidates,overlay,guarded
from fields import match,heuristic,slots
from collections import Counter,defaultdict
import re, numpy as np
def keytext(x):return re.sub(r"\s+","",x)
def reason(k,p,truth):
    s=p["text"].strip()
    if not truth:return "extra_on_absent" if s else "correct_absent"
    if not s:return "missing"
    if match(k,s,truth,REG):return "match"
    p=keytext(s);targets=[keytext(x["text"]) for x in truth]
    if any(p in t for t in targets):return "part_of_gold"
    if any(t and t in p for t in targets):return "contains_extra_text"
    loose=lambda t:re.sub(r"[^\w]","",t.casefold())
    if any(loose(p)==loose(t) for t in targets):return "case_or_punctuation"
    return "other_text"
def main():
    co=read(HERE/"cohorts.json"); prm=read(HERE/"parameters.json"); counts={}; rows={}
    ids=co["registration_holdout"]["Short-Form"]
    for i in ids:
        d=document(i);g=read(WORK/"store"/"secondary_score_labels"/(i+".json"));base=heuristic(d,slots(d))
        t,c=candidates(d); old=overlay(base,t,c,prm["rules"]);new=guarded(base,t,c,prm["adapt"],prm["gate"])
        for k in NAME_KEYS:
            q="-1:"+k;prev=reason(k,old[q],g["single"].get(k,[]));now=reason(k,new[q],g["single"].get(k,[]))
            v=counts.setdefault(k,{"outcome":Counter(),"transition":Counter(),"loss_of_correct":Counter(),"gain_of_correct":Counter()})
            v["outcome"][now]+=1;v["transition"][prev+" -> "+now]+=1
            if prev=="match" and now!="match":v["loss_of_correct"][now]+=1
            if prev!="match" and now=="match":v["gain_of_correct"][prev]+=1
    for stage in ("dev","score"):
        ad=[json.loads(x) for x in (HERE/("ad-buy-form_"+stage+".jsonl")).read_text().splitlines()]
        for split in ("dev","supplement") if stage=="dev" else ("strict","mixed","known"):
            part=[a for a in ad if a["split"]==split] if stage=="dev" else [a for a in ad if ("utl" if split=="strict" else split) in REGISTRY.get(a["id"],{}).get("cohorts",[])]
            by=defaultdict(list)
            for a in part:by[a["id"]].append(a)
            sums={}
            for i,ii in by.items():
                delta=np.mean([a["scores"]["layout_offsets"]["loss"]-a["scores"]["baseline"]["loss"] for a in ii]);cat="harm" if delta>1e-10 else "gain" if delta< -1e-10 else "tie"
                rec=sums.setdefault(cat,{"documents":0,"row_error_difference":Counter(),"changed_cells":0})
                rec["documents"]+=1
                for a in ii:
                    rec["changed_cells"]+=a["changed_cells"]["layout_offsets"]
                    for k in ROW:rec["row_error_difference"][k]+=a["scores"]["layout_offsets"]["field_row_errors"][k]-a["scores"]["baseline"]["field_row_errors"][k]
            rows[split]=sums
    dump(HERE/"error_analysis.json",{"fresh_short":counts,"ad_layout_vs_baseline":rows})
if __name__=="__main__":main()
