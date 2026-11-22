from base import *
from registration import GAPS,K,pick_tag,value,confusion,f1
from datetime import datetime,timezone

def run():
    path=ROOT/"results/policy_freeze.json"
    if path.exists():return
    ce,ne,r,l,rr=[jread(ROOT/"results"/(s+"_summary.json")) for s in ("cell","neural","rows","label","reg")]
    def best_gap(gap):
        scores=[];harms=retained=0
        for i in SHORT:
            aux=[j for j in REG_FIT if ROWINFO[i]["component"]!=ROWINFO[j]["component"]]
            tag=pick_tag([j for j in SHORT if i!=j]+aux,K,"short")
            g=gold(i)["single"].get(K,[]);a=value(i,K,tag,"N00",gap);b=value(i,K,tag,"N11",gap)
            scores.append(confusion(K,b,g));harms+=int(confusion(K,a,g)[0] and not scores[-1][0]);retained+=a["text"]==b["text"]
        return f1(scores),-harms,retained,gap
    gap=max(GAPS,key=best_gap);tag=pick_tag(SHORT+REG_FIT,K,"short")
    prev=jread(OLD/"evidence/parameters.json")["adapt"]["short"][K];assert tag==prev
    files=[*(ROOT/"design").glob("*"),*(ROOT/"models").glob("*.joblib"),
           *(ROOT/"models").glob("*.npz"),*(ROOT/"src").glob("*.py")]
    save(path,{"utc":datetime.now(timezone.utc).isoformat(),"source_sha256":{str(f.relative_to(ROOT)):shafile(f) for f in files},
        "arms":{"AD_CELLS":{"C":ce["C"],"T":ce["T"],"advance":ce["means"]["C11"]<ce["means"]["C00"],"secondary":"C01"},
                "REG_NAMES":{"gap":gap,"tag":tag,"advance":rr["arms"]["N11"]["f1"]>rr["arms"]["N00"]["f1"]},
                "AD_ROWS":{"control":r["chosen"],"pseudo":r["pseudo"],"advance":r["method"]<r["base"]},
                "AD_LABELS":{"K":l["primary_budget"],"control":l["production_comparator"],"advance":l["outer_losses"]["future"]<l["outer_losses"]["inner_selected"]}},
        "external_frame":{"FARA":{"dates":["2024-01-01","2024-12-31"],"form":"Short-Form","frame_order":"stable SHA256 per public document; organization-disjoint; one representative per group for initial annotation queue"},"FCC":{"dates":["2024-01-01","2024-12-31"],"type":"broadcast orders / contracts","frame":"public OPIF station political file or year-filtered official catalog; duplicates and unidentifiable layouts excluded"},"gold":"independent double annotation, separate tie adjudicator, results hidden"},
        "external_release":False,"external_gold_reads":0,"public_intake":"catalog metadata only until exposure checks and independent annotation arrangements",
        "historical_replay":"exposed VRDU only, prior score cache as control, predictions sealed before any newly computed score"})
if __name__=="__main__":run()
