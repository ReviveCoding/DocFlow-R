"""Export CPU-only inference functions and test them against the original Python pipeline."""
from cells import *
from registration import K,value
from joblib import load
import ast,zipfile

def definitions(path,keys):
    s=Path(path).read_text(encoding="utf8");tree=ast.parse(s)
    found={n.name:ast.get_source_segment(s,n) for n in tree.body if isinstance(n,ast.FunctionDef)}
    return "\n\n".join(found[k] for k in keys)+"\n"
def run():
    out=ROOT/"deployment";out.mkdir(exist_ok=True);src=ROOT/"src"
    header="""from pathlib import Path
import json,re,bisect
from collections import defaultdict,Counter
from statistics import median
import numpy as np
from scipy.optimize import linear_sum_assignment
from data import AD, REG, ROW, ANCHORS, score_fp, norm
from fields import center, val, box_union
KEYS=("sub_amount","program_desc")
NAME_KEYS=("registrant_name","foreign_principle_name")
COLUMNS=("program_start_date","program_end_date","program_desc","channel")
K=NAME_KEYS[1]
"""
    text=(src/"cells.py").read_text();header+=text[text.index("HEADER="):text.index("def geom(")]
    body=definitions(src/"cells.py",["geom","proposals","dispatch"]).replace('d=doc(i);rr=table(p)','d=i;rr=table(p)')
    body+=definitions(OLD/"evidence/row_assignment.py",["table","regroup"])
    body+=definitions(OLD/"evidence/template_route.py",["landmarks","choose"])
    body+=definitions(OLD/"evidence/name_spans.py",["clean","make_value","template","candidates","guarded"])
    body+=definitions(src/"registration.py",["blank_supported","stopped"])
    body+="""
PARAM=json.loads((Path(__file__).parent/'serving_parameters.json').read_bytes())
def augment(doc,base,enhanced):
    if doc["corpus"]==AD:
        route,_,_=choose(landmarks(doc),PARAM["landmarks"])
        if enhanced:
            cs=proposals(doc,base)
            if cs:
                X=np.asarray([c["f"] for c in cs])
                z=(X-np.asarray(PARAM["mean"]))/np.asarray(PARAM["scale"])
                scores=1/(1+np.exp(-np.clip(z@np.asarray(PARAM["coef"])+PARAM["intercept"],-700,700)))
            else:scores=[]
            base=dispatch(base,cs,scores,PARAM["T"],"C11")
        return regroup(base,route,PARAM["row_offsets"],"layout_offsets")
    typ,opts=candidates(doc)
    result=guarded(base,typ,opts,PARAM["adapt"],PARAM["gate"])
    if enhanced and typ=="short":
        cand=opts.get(K,{}).get(PARAM["short_tag"]);sid="-1:"+K
        if blank_supported(doc,typ,opts,cand):result[sid]=val()
        elif cand:result[sid]=stopped(doc,cand,PARAM["gap"])
    return result
def with_review_protection(doc,pred,reviewed,enhanced):
    out=augment(doc,pred,enhanced)
    for sid in reviewed:
        if out.get(sid)==pred.get(sid):continue
        prefix,key=sid.split(":",1)
        if prefix=="-1":out[sid]=pred[sid];continue
        touched=[s for s in out if s.split(":",1)[1]==key and not s.startswith("-1:")]
        for s in touched:del out[s]
        out.update({s:v for s,v in pred.items() if s.split(":",1)[1]==key and not s.startswith("-1:")})
    return out
"""
    (out/"serving_policy.py").write_text(header+body,encoding="utf8")
    p=jread(OLD/"evidence/parameters.json");seal=jread(ROOT/"results/policy_freeze.json");model=load(ROOT/"models/cell_selector.joblib")
    sc,lr=model.steps[0][1],model.steps[1][1]
    pars={k:p[k] for k in ("row_offsets","gate","adapt")}
    pars.update(mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),coef=lr.coef_[0].tolist(),intercept=lr.intercept_[0],
                T=seal["arms"]["AD_CELLS"]["T"],short_tag=seal["arms"]["REG_NAMES"]["tag"],gap=seal["arms"]["REG_NAMES"]["gap"],
                landmarks=jread(OLD/"evidence/landmarks.json"))
    save(out/"serving_parameters.json",pars)
    sys.path.insert(0,str(out));import serving_policy as sp
    checked=0
    for i in [i for i,m in REGISTRY.items() if m["role"]=="dev"]:
        d=doc(i);base=frozen_pred(d["corpus"],i,17)
        for enhanced in (True,False):
            pp=sp.augment(d,base,enhanced)
            if d["corpus"]==AD:
                r,off=incoming("1234",i);cs=proposals(i,base);prob=model.predict_proba([c["f"] for c in cs])[:,1] if cs else []
                ref=regroup(dispatch(base,cs,prob,pars["T"],"C11" if enhanced else "C00"),r,off,"layout_offsets")
            else:
                from name_spans import guarded,candidates
                typ,opts=candidates(d);ref=guarded(base,typ,opts,pars["adapt"],pars["gate"])
            assert pp==ref,(i,enhanced);checked+=1
    for i in SHORT:
        v=sp.augment(doc(i),basic(i),True)
        assert v.get("-1:"+K)==value(i,K,pars["short_tag"],"N11",pars["gap"]);checked+=1
    save(ROOT/"results/serving_export_parity.json",dict(document_arms=checked,exact_matches=checked,real_development_documents=59,short_development_documents=12,policy_sha256=shafile(out/"serving_policy.py"),parameters_sha256=shafile(out/"serving_parameters.json")))
    runner=(src/"windows_service.py").read_text()
    runner=runner.replace('OUT=HERE/"service_receipts"','OUT=HERE/"integrated_receipts"')
    runner=runner.replace('["legacy","gate","skip"]','["current","enhanced"]').replace('["skip","gate","legacy"]','["enhanced","current"]')
    runner=runner.replace('if arm=="gate":','if arm in ("current","enhanced"):')
    runner=runner.replace('return after,[{k:v','from serving_policy import with_review_protection\n        after=with_review_protection(d,after,review_ids,arm=="enhanced")\n        return after,[{k:v')
    runner=runner.replace('exe=str(Path(sys.executable).resolve());runner=', 'while not (HERE/"service_receipts"/"9-legacy.json").exists():time.sleep(15)\n    exe=str(Path(sys.executable).resolve());runner=')
    (out/"integration_service.py").write_text(runner,encoding="utf8")
    with zipfile.ZipFile(ROOT/"cache/deployment.zip","w",zipfile.ZIP_DEFLATED) as z:
        for n in ("serving_policy.py","serving_parameters.json","integration_service.py"):z.write(out/n,n)
    print(checked)
if __name__=="__main__":run()
