"""Independently run the preregistered interval calculator on already scored development and regression rows."""
from analyze import *
import csv,gzip,sys
sys.path.insert(0,str(ROOT/"design"))
from paired_interval import paired_summary

def run():
    out=[];cases={};stats=jread(ROOT/"results/statistics.json")
    def loss_scope(name,kind,data,target):
        cases[name]=(kind,target)
        for i,g,s,c,m in data:out.append({"scope":name,"contrast":kind,"document_id":i,"cluster_id":g,"seed":str(s),"control_loss":c,"method_loss":m})
    nn=lines("neural_transfer.jsonl.gz")
    for role in ("dev","refresh","both"):
        rs=[r for r in nn if role=="both" or r["role"]==role]
        loss_scope("neural_"+role,"AD_CELLS",[(r["id"],r["group"],r["seed"],r["scores"]["C00"]["loss"],r["scores"]["C11"]["loss"]) for r in rs],stats["neural"][role]["C11"])
        loss_scope("rows_"+role,"AD_ROWS",[(r["id"],r["group"],r["seed"],r["rows"]["R_best"]["loss"],r["rows"]["R_shrink"]["loss"]) for r in rs],stats["neural"][role]["rows"])
    arc=lines("archived_scores.jsonl.gz")
    for scope,filt in [("mixed",lambda r:r["old"]),("strict",lambda r:"utl" in r["cohorts"]),("known",lambda r:"known" in r["cohorts"])]:
        vs=[r for r in arc if r["arm"]=="C11" and filt(r)]
        loss_scope("historical_"+scope,"AD_CELLS",[(r["id"],r["group"],r["seed"],r["base"]["loss"],r["method"]["loss"]) for r in vs],stats["archived"][scope])
    ls=lines("label_oof.jsonl.gz");ctl=jread(ROOT/"results/label_summary.json")["fold_choices"]
    by={(r["id"],r["seed"],r["policy"]):r for r in ls if r["K"]==60}
    loss_scope("future_budget60","AD_LABELS",[(i,ROWINFO[i]["component"],s,by[i,s,ctl[str(fold(i))]["comparator"]]["loss"],by[i,s,"future"]["loss"]) for i in AD_FIT for s in SEEDS],stats["label_oof"]["60"]["future"])
    regs=lines("reg_predictions.jsonl");rd={(r["id"],r["arm"]):r for r in regs}
    for name,data,target in [("names_development",[(i,ROWINFO[i]["component"],rd[i,"N00"]["counts"],rd[i,"N11"]["counts"]) for i in SHORT],stats["names_oof"]["N11"]),
                              ("names_historical",[(r['id'],r['group'],r['base'],r['method']) for r in arc if r['arm']=="N11"],stats['archived']['names'])]:
        cases[name]=("REG_NAMES",target)
        for i,g,c,m in data:
            entry={"scope":name,"contrast":"REG_NAMES","document_id":i,"cluster_id":g,"seed":"fixed"}
            entry.update(dict(zip(("control_tp","control_fp","control_fn","method_tp","method_fp","method_fn"),c+m)));out.append(entry)
    compare={}
    for name,(kind,target) in cases.items():
        rows=[v for v in out if v["scope"]==name];expected={v["document_id"]:v["cluster_id"] for v in rows}
        result=paired_summary(rows,kind,expected)
        assert result["draws"]==20000 and result["documents"]==target["documents"] and result["clusters"]==target["clusters"]
        assert np.isclose(result["delta_method_minus_control"],target["delta"],atol=1.e-12,rtol=0)
        assert np.allclose(result["adjusted_98_75"],target["interval_98_75"],atol=1.e-12,rtol=0)
        compare[name]=result
    fields=["scope","contrast","document_id","cluster_id","seed","control_loss","method_loss","control_tp","control_fp","control_fn","method_tp","method_fp","method_fn"]
    with gzip.open(ROOT/"results/preregistered_interval_input.csv.gz","wt",newline="",encoding="utf8") as file:
        w=csv.DictWriter(file,fieldnames=fields);w.writeheader();w.writerows(out)
    save(ROOT/"results/preregistered_interval_verification.json",{"original_protocol_code":shafile(ROOT/"design/paired_interval.py"),"checks":compare,"tolerance":1.e-12,"not_external_confirmation":True})
    print(len(compare),"registered-calculator reconciliations",flush=True)
if __name__=="__main__":run()
