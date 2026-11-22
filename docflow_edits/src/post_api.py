from freeze import *
import live_policy as L
from http.server import BaseHTTPRequestHandler,HTTPServer
from threading import Thread
from urllib.request import urlopen,Request
import subprocess,random
from collections import Counter
def sha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def run(b,arm):
    ids=jread(R/'freeze.json')['service_roster'];random.Random(20261122+b).shuffle(ids)
    cases={}
    for i in ids:
        c=REGISTRY[i]['corpus'];raw=frozen_pred(c,i,17)
        reviews=packed(f'results/evaluations/dev/{c}-17-predicted_net_benefit-predicted_net_benefit-11.json')['documents'][i]['actions']
        cases[i]=(doc(i),raw,[e['sid'] for e in reviews if e['action']=='review'])
    def predict(i):
        d,p,rr=cases[i]
        if arm=='current':
            start=clock();out=S.with_review_protection(d,p,rr,True);meta={};cost=clock()-start
        else:out,meta,cost=L.apply(d,p,rr,probe=True)
        assert all(out.get(k)==p.get(k) for k in rr)
        for x in meta.values():
            v=x.get('evidence') or x.get('value')
            if v and v.get('text'):
                w=d['pages'][v['page']];ids0=v['words'];assert ' '.join(w[t][0] for t in ids0)==v['text'] and box_union([w[t][1] for t in ids0])==v['box']
        return {'values':out,'states':meta},cost
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])));r,elapsed=predict(body['id']);out=json.dumps([r,elapsed]).encode();self.send_response(200);self.send_header('Content-Length',str(len(out)));self.end_headers();self.wfile.write(out)
        def log_message(self,*args):pass
    api=HTTPServer(('127.0.0.1',0),Handler);th=Thread(target=api.serve_forever,daemon=True);th.start()
    def query(i):
        req=Request(f'http://127.0.0.1:{api.server_port}/v2/postprocess',data=json.dumps({'id':i}).encode(),method='POST');st=clock()
        with urlopen(req,timeout=30) as f:v,t=json.load(f)
        return clock()-st,t,sha(v),len(v['states'])
    try:
        cold=query(ids[0])[0];warm=[query(i)[0] for i in ids[:3]];data=[query(i) for i in ids];ref=[sha(predict(i)[0]) for i in ids]
        return dict(block=b,arm=arm,ids=ids,cold=cold,warm=warm,end_to_end=[x[0] for x in data],post=[x[1] for x in data],matched=sum(x[2]==k for x,k in zip(data,ref)),action_counts=[x[3] for x in data],reviews=sum(len(t[2]) for t in cases.values()),hashes=[x[2] for x in data])
    finally:api.shutdown();api.server_close()
if __name__=='__main__':
    if len(sys.argv)>1:
        b=int(sys.argv[1]);a=sys.argv[2];save(R/f'post_{b}_{a}.json',run(b,a))
    else:
        for b in range(10):
            for a in (('current','shadow') if b%2==0 else ('shadow','current')):
                subprocess.run([sys.executable,__file__,str(b),a],check=True)
