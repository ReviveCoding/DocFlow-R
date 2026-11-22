"""Identical frozen seed outputs on the original development and refresh documents."""
from cells import *
from rows import simple,corrected
from joblib import load
from fields import doc_score

def run():
    start=clock();setting=jread(ROOT/"results/cell_summary.json");rc=jread(ROOT/"results/rows_summary.json")
    model=load(ROOT/"models/cell_selector.joblib");T=setting["T"];out=[]
    for i,m in sorted(REGISTRY.items()):
        if m["corpus"]!=AD or m["role"] not in ("dev","refresh"):continue
        scorer0=scorer(i);route,offsets=incoming("1234",i)
        for seed in SEEDS:
            raw=frozen_pred(AD,i,seed);cs=proposals(i,raw);y,coverage=assignment(cs,gold(i))
            _,oldcov=assignment([c for c in cs if c["old"]],gold(i))
            probs=model.predict_proba([c["f"] for c in cs])[:,1] if cs else []
            stats={};c00=None
            for arm,keys in [("C00",KEYS),("C10",KEYS),("C01",KEYS),("C11",KEYS),("amount",(KEYS[0],)),("desc",(KEYS[1],))]:
                p=dispatch(raw,cs,probs,T,arm,keys)
                assert {k:v for k,v in raw.items() if k.startswith("-1:")}=={k:v for k,v in p.items() if k.startswith("-1:")}
                p=regroup(p,route,offsets,"layout_offsets");stats[arm]=scorer0.score(p)
                if arm=="C00":c00=p
                if arm=="C11":
                    # New slots must enter the reference scorer. Compare error and mass to the fast scorer.
                    ss=[{"sid":key,"row":int(key.split(":")[0]),"key":key.split(":")[1]} for key in sorted(p,key=lambda s:(int(s.split(":")[0]),s.split(":")[1]))]
                    ref=doc_score(doc(i),ss,p,gold(i))
                    assert (ref["weighted_errors"],ref["gold_mass"])==(stats[arm]["weighted_errors"],stats[arm]["gold_mass"])
                    for cc in cs:
                        if cc["old"]:continue
                        v=cc["v"];words=doc(i)["pages"][v["page"]]
                        assert v["text"]==" ".join(words[j][0] for j in v["words"]) and v["box"]==box_union([words[j][1] for j in v["words"]])
            base=simple(raw,"1234",i,rc["chosen"]);adapt,active=corrected(base,"1234","shrink",int(rc["pseudo"]))
            summary={"R_best":scorer0.score(base),"R_shrink":scorer0.score(adapt)}
            out.append(dict(id=i,role=m["role"],group=m["template"],seed=seed,reach=coverage,original_reach=oldcov,scores=stats,rows=summary,active=active))
    stream(ROOT/"results/neural_transfer.jsonl.gz",out)
    report={}
    for role in ("dev","refresh"):
        rr=[r for r in out if r["role"]==role]
        report[role]={k:float(np.mean([r["scores"][k]["loss"] for r in rr])) for k in rr[0]["scores"]}
        report[role].update({k:float(np.mean([r["rows"][k]["loss"] for r in rr])) for k in rr[0]["rows"]})
    save(ROOT/"results/neural_summary.json",{"by_role":report,"document_seeds":len(out),"wall_seconds":clock()-start})
    print(report)
if __name__=="__main__":run()
