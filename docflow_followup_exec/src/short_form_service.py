"""A separate local HTTP study of the Short Form name branch with cached OCR as input."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer
from threading import Thread
from urllib.request import Request,urlopen
from time import perf_counter,process_time
import hashlib,json,os,sys,random,subprocess,statistics
ROOT=Path(__file__).resolve().parents[1]
def sha(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
def child(block,arm):
    from base import OLD,SHORT,jread
    sys.path.insert(0,str(ROOT/"deployment"))
    from serving_policy import augment,K
    from data import REG,load_document
    from fields import heuristic,slots
    import numpy as np
    ids=sorted(SHORT);random.Random(20261122+block).shuffle(ids);allowed=set(ids)
    def reply(i):
        if i not in allowed:raise ValueError("outside service roster")
        d=load_document(i);base=heuristic(d,slots(d));p=augment(d,base,arm=="new")
        return {k:p.get("-1:"+k) for k in (K,"registrant_name")}
    reference={i:sha(reply(i)) for i in ids}
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            q=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if q.get("id") not in allowed:self.send_error(400);return
            raw=json.dumps(reply(q["id"]),ensure_ascii=False,separators=(",",":")).encode()
            self.send_response(200);self.send_header("Content-Length",str(len(raw)));self.end_headers();self.wfile.write(raw)
    srv=HTTPServer(("127.0.0.1",0),Handler);th=Thread(target=srv.serve_forever,kwargs={"poll_interval":.01},daemon=True);th.start()
    def call(i):
        req=Request("http://127.0.0.1:"+str(srv.server_port)+"/predict",data=json.dumps({"id":i}).encode(),headers={"Content-Type":"application/json"});t=perf_counter();c=process_time()
        with urlopen(req,timeout=25) as res:raw=res.read();assert res.status==200
        return {"id":i,"elapsed":perf_counter()-t,"cpu":process_time()-c,"output":sha(json.loads(raw)),"expected":reference[i]}
    try:
        cold=call(ids[0])["elapsed"]
        for i in ids[:3]:call(i)
        rows=[call(i) for i in ids]
    finally:srv.shutdown();th.join();srv.server_close()
    print(json.dumps({"block":block,"arm":arm,"cold":cold,"rows":rows}))
def main():
    if len(sys.argv)>1:child(int(sys.argv[1]),sys.argv[2]);return
    import numpy as np
    rec=[];st=perf_counter();out=ROOT/"results/short_form_service.json"
    if out.exists():return
    for b in range(10):
        arms=("old","new") if b%2==0 else ("new","old")
        for a in arms:
            call=subprocess.run([sys.executable,__file__,str(b),a],cwd=ROOT,check=True,capture_output=True,text=True,env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"))
            rec.append(json.loads(call.stdout))
    indexed={(r["block"],r["arm"]):r for r in rec};vec={};tot={};changes=[]
    for b in range(10):
        old,new=(indexed[b,a]["rows"] for a in ("old","new"))
        assert [r["id"] for r in old]==[r["id"] for r in new]
        changes.append(sum(v["output"]!=w["output"] for v,w in zip(old,new)))
    for a in ("old","new"):
        docs=[v for r in rec if r["arm"]==a for v in r["rows"]];tt=[r["elapsed"] for r in docs]
        vec[a]=np.array([np.quantile([v["elapsed"] for v in indexed[b,a]["rows"]],.95) for b in range(10)])
        tot[a]={"requests":len(docs),"parity":sum(v["output"]==v["expected"] for v in docs),"p50":float(np.quantile(tt,.5)),"p95":float(np.quantile(tt,.95)),"p99":float(np.quantile(tt,.99)),"block_p95_mean":float(vec[a].mean())}
    idx=np.random.default_rng(20261122).integers(10,size=(10000,10));rat=vec["new"][idx].mean(1)/vec["old"][idx].mean(1)
    o={"scope":"separate Linux CPU HTTP Short Form name service, 12 previously seen development organizations, local canonical OCR and heuristic base, no GPU, no PDF OCR time","arms":tot,"point":float(vec["new"].mean()/vec["old"].mean()),"ci95":np.quantile(rat,[.025,.975]).tolist(),"changed_per_block":changes,"records":rec,"wall_seconds":perf_counter()-st}
    out.write_text(json.dumps(o,separators=(",",":")),encoding="utf8")
    print("short CPU HTTP",tot,o["point"],o["ci95"],changes,flush=True)
if __name__=="__main__":main()
