"""Check four shipped inference paths against original per-document measurements."""
from common import *
from row_assignment import RowScorer
from run_study import name_score
from fields import slots
import tempfile,subprocess,platform
import numpy as np,scipy,sklearn
def main():
    logs={}
    cli=HERE/"apply_document.py"
    with tempfile.TemporaryDirectory() as tmp:
        t=Path(tmp)
        def invoke(i,tag,base=None):
            path=t/(tag+".json"); cmd=[sys.executable,"-B",str(cli),"--ocr",str(WORK/"store"/"ocr"/(i+".json")),"--output",str(path)]
            if base is not None:
                pin=t/(tag+"-input.json");dump(pin,base);cmd+=["--predictions",str(pin)]
            subprocess.run(cmd,check=True);return read(path)["prediction"]
        rows=[json.loads(x) for x in (HERE/"ad_incoming_layout.jsonl").read_text().splitlines()]
        a=next(r for r in rows if r["split"]=="dev" and r["seed"]==17 and r["layout"]!="*" and r["scores"]["incoming"]["loss"]!=r["scores"]["baseline"]["loss"])
        i=a["id"];p=invoke(i,"ad_saved",frozen_pred(AD,i,17)); s=RowScorer(fit_gold(i)).score(p)
        assert s==a["scores"]["incoming"];logs["ad_saved"]=[i,s["loss"]]
        r=next(json.loads(x) for x in (HERE/"cpu_table_runs.jsonl").read_text().splitlines() if json.loads(x)["split"]=="fresh")
        i=r["id"];p=invoke(i,"ad_cpu");s=RowScorer(scored_gold(i)).score(p);assert s==r["scores"]["cpu_aligned"];logs["ad_cpu"]=[i,s["loss"]]
        rr=[json.loads(x) for x in (HERE/"registration-form_score.jsonl").read_text().splitlines()]
        for split,tag in (("previous_final","reg_saved"),("fresh_Short-Form","reg_cpu")):
            r=next(r for r in rr if r["split"]==split and r["seed"] in (0,17) and r["changed_fields"]["guarded_adapt"])
            i=r["id"];base=frozen_pred(REG,i,17) if r["seed"]==17 else None
            p=invoke(i,tag,base);d=document(i);s=name_score(d,slots(d),scored_gold(i),p);assert s==r["scores"]["guarded_adapt"];logs[tag]=[i,s["loss"]]
    dump(HERE/"verification.json",{"cli_score_equality":logs,"platform":platform.platform(),"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__,"archive_sha256":sha(INPUT/"DocFlow_R_Final_Execution_Evidence.zip"),"cuda_visible_devices":os.environ["CUDA_VISIBLE_DEVICES"],"standalone_cli_modes":4})
if __name__=="__main__":main()
