from cells import *
from scipy.optimize import linear_sum_assignment
from functools import lru_cache
from joblib import load

def gold_cells_result(p,rows):
    pred=[r for n,r in sorted(table(p).items())];n=max(len(rows),len(pred))
    M=np.zeros((n,n),int);cache={}
    def ok(k,v,g):
        pair=k,v["text"],g["text"]
        if pair not in cache:cache[pair]=match(k,pair[1],[g],AD)
        return cache[pair]
    for a in range(n):
        for b in range(n):
            g=rows[a] if a<len(rows) else {};v=pred[b] if b<len(pred) else {}
            M[a,b]=sum(weight(k) for k in set(g)|set(v) if k not in g or k not in v or not ok(k,v[k],g[k]))
    aa,bb=linear_sum_assignment(M)
    right={};perfect=set()
    for a,b in zip(aa,bb):
        if a>=len(rows):continue
        if b<len(pred):
            if M[a,b]==0:perfect.add(a)
            for k,g in rows[a].items():right[a,k]=k in pred[b] and ok(k,pred[b][k],g)
    return perfect,right
def qualifying(k,gs,values):
    lex=any(match(k,v["text"],[gs],AD) for v in values)
    spatial=any(v.get("box") and v["page"]==gs["page"] and gs.get("box") and
                iou([b/1000 for b in v["box"]],gs["box"])>=.30 and match(k,v["text"],[gs],AD) for v in values)
    return lex,spatial
def work():
    registry={r["id"]:r for r in [json.loads(s) for s in (ROOT/"results/cell_oof.jsonl").open()]}
    result=[];per=Counter()
    for f in FOLDS:
        mask=mid(set(FOLDS)-{f});r=next(r for r in registry.values() if r["fold"]==f);m=fitted(mask,r["C"]);T=r["T"]
        for i in group_ids(AD_FIT,[f]):
            raw=cached_base(mask,i);cs,_,_,_=cached_candidates(mask,i)
            probs=m.predict_proba([v["f"] for v in cs])[:,1] if cs else []
            route,params=incoming(mask,i);before=regroup(raw,route,params,"layout_offsets")
            after=regroup(dispatch(raw,cs,probs,T,"C11"),route,params,"layout_offsets");g=gold(i)
            old,old_ok=gold_cells_result(before,g["rows"]);new,yes=gold_cells_result(after,g["rows"])
            assert len(old)==registry[i]['scores']['C00']["perfect_rows"] and len(new)==registry[i]['scores']['C11']["perfect_rows"]
            failures=Counter(); harms=Counter();selected={k:[v for s,v in after.items() if not s.startswith("-1:") and s.split(":")[1]==k and v["text"]] for k in KEYS}
            for rowno,gr in enumerate(g["rows"]):
                for k,gs in gr.items():
                    if k not in KEYS:continue
                    if yes.get((rowno,k),False):state="credited_after_row_matching"
                    else:
                        a,b=qualifying(k,gs,[c["v"] for c in cs if c["k"]==k])
                        _,sel=qualifying(k,gs,selected[k])
                        state=("no_value_candidate" if not a else "no_spatial_candidate" if not b else "reachable_unselected" if not sel else "selected_wrong_row_or_competing_duplicate")
                    failures[k+"|"+state]+=1
                    if old_ok.get((rowno,k),False) and not yes.get((rowno,k),False):harms[k+"|"+state]+=1
            result.append(dict(id=i,fold=f,gold_rows=len(g["rows"]),perfect_still=len(old&new),perfect_lost=len(old-new),perfect_gained=len(new-old),
                               residual_first_stage=dict(failures),previously_correct_field_harms=dict(harms)))
    stream(ROOT/"results/row_damage.jsonl",result)
    print("row provenance",len(result))
if __name__=="__main__":work()
