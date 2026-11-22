"""Interaction, row matching and source integrity on registered development documents."""
from collections import Counter
from joblib import load
from cells import *
from row_damage import gold_cells_result
from rows import corrected
from analyze import lines,boot
from data import norm

def count_fields(pred,gold_rows):
    _,right=gold_cells_result(pred,gold_rows)
    predicted=table(pred);out={}
    for key in KEYS:
        p=sum(key in r for r in predicted.values())
        n=sum(key in r for r in gold_rows)
        tp=sum(bool(ok) for (_,k),ok in right.items() if k==key)
        out[key]={"tp":tp,"fp":p-tp,"fn":n-tp,"predicted":p,"gold":n,"shortage":max(n-p,0),"excess":max(p-n,0)}
    return out

def evaluate(i,mask,seed,raw,cs,probs,threshold,pseudo):
    route,off=incoming(mask,i);d=doc(i);s=scorer(i)
    rec={"id":i,"seed":seed,"pages":len(d["pages"]),"group":ROWINFO[i]["component"] if i in ROWINFO else REGISTRY[i]["template"],
         "role":REGISTRY[i]["role"],"arms":{},"cell_counts":{},"row_changes":{}}
    g=gold(i)["rows"];rec["gold_rows"]=len(g)
    desc=[r[KEYS[1]] for r in g if KEYS[1] in r]
    def multi(v):
        words=v.get("words") or []
        if not words:return False
        ws=[d["pages"][v["page"]][j][1] for j in words]
        return max(center(b)[1] for b in ws)-min(center(b)[1] for b in ws)>max(4,np.median([b[3]-b[1] for b in ws])*.8)
    rec["multiline_description"]=any(multi(v) for v in desc)
    rec["sparse_rows_le3"]=len(g)<=3
    for ce in ("C00","C11"):
        p=dispatch(raw,cs,probs,threshold,ce);old=regroup(p,route,off,"layout_offsets")
        corr,active=corrected(old,mask,"shrink",pseudo)
        rec["arms"][ce+"/current"]=s.score(old)["loss"]
        rec["arms"][ce+"/shrink"]=s.score(corr)["loss"]
        rec["cell_counts"][ce]=count_fields(old,g)
        rec["row_changes"][ce]={"eligible_blocks":active["eligible_blocks"],"active_blocks":active["updated_blocks"],
                         "changed_assignment":any(old.get(k)!=corr.get(k) and (old.get(k,{}).get("text") or corr.get(k,{}).get("text")) for k in set(old)|set(corr))}
    return rec

def main():
    byfold=jread(ROOT/"results/rows_summary.json");oofs=lines("cell_oof.jsonl");seen=[]
    for f in FOLDS:
        mask=mid(set(FOLDS)-{f});selected=[r for r in oofs if r["fold"]==f]
        model=fitted(mask,selected[0]["C"]);lam=int(byfold["fold_choices"][str(f)][1])
        for row in selected:
            i=row["id"];cs,*_=cached_candidates(mask,i);raw=cached_base(mask,i);pr=model.predict_proba([c["f"] for c in cs])[:,1] if cs else []
            r=evaluate(i,mask,17,raw,cs,pr,row["T"],lam)
            for a in ("C00","C11"):assert abs(r["arms"][a+"/current"]-row["scores"][a]["loss"])<1e-12
            seen.append(r)
    settings=jread(ROOT/"results/cell_summary.json");model=load(ROOT/"models/cell_selector.joblib");neural=lines("neural_transfer.jsonl.gz")
    for old in neural:
        i=old["id"];s=old["seed"];raw=frozen_pred(AD,i,s);cs=proposals(i,raw);pr=model.predict_proba([c["f"] for c in cs])[:,1] if cs else []
        r=evaluate(i,"1234",s,raw,cs,pr,settings["T"],int(byfold["pseudo"]))
        for a in ("C00","C11"):assert abs(r["arms"][a+"/current"]-old["scores"][a]["loss"])<1e-12
        seen.append(r)
    def agg(items):
        output={}
        for ce in ("C00","C11"):
            src,alt=ce+"/current",ce+"/shrink"
            output[ce]=boot([(r["id"],r["group"],[r["arms"][src],r["arms"][alt]]) for r in items])[0]
            output[ce]["changed_assignments"]=sum(bool(r["row_changes"][ce]["changed_assignment"]) for r in items)
            sums={k:dict(sum((Counter(r["cell_counts"][ce][k]) for r in items),Counter())) for k in KEYS}
            output[ce]["cells"]=sums
        return output
    groups={}
    for role in ("fit","dev","refresh"):
        rr=[r for r in seen if r["role"]==role]
        for key,sub in {"all":rr,"sparse":[r for r in rr if r["sparse_rows_le3"]],"multiline":[r for r in rr if r["multiline_description"]],"multipage":[r for r in rr if r["pages"]>1]}.items():
            if sub:groups[role+"/"+key]=agg(sub)
    # Candidate availability per name role in each preassigned form.
    parsed=lines("reg_roles.jsonl");reg={}
    for form in sorted({r["form"] for r in parsed}):
        for col in NAME_KEYS:
            q=[r for r in parsed if r["form"]==form and r["field"]==col];total=Counter()
            for r in q:
                total.update({"docs":1,"present":int(r["present"]),"available":int(r["candidate_count"]>0),"reachable":int(r["reachable"])})
                if "counts" in r:total.update(dict(zip(("tp","fp","fn"),r["counts"])))
            reg[form+"/"+col]=dict(total)
    stream(ROOT/"results/factorial_records.jsonl.gz",seen)
    save(ROOT/"results/development_diagnostics.json",{"conditional_row_interaction":groups,"name_role_coverage":reg})
    print("Development subset interactions",len(seen),len(groups),flush=True)
if __name__=="__main__":main()
