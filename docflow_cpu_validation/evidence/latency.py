"""Ten paired input orders for the two shipped postprocessors on cached inputs, without neural execution."""
from common import *
from row_assignment import regroup
from name_spans import candidates,guarded
from template_route import choose,landmarks
from collections import defaultdict
import time,random
import numpy as np
def main():
    params=read(HERE/"parameters.json"); refs=read(HERE/"landmarks.json")
    ids=sorted(i for i,v in REGISTRY.items() if v["role"]=="dev")
    docs={i:document(i) for i in ids};pred={i:frozen_pred(docs[i]["corpus"],i,17) for i in ids}
    def apply(i):
        if docs[i]["corpus"]==AD:
            route,_,_=choose(landmarks(docs[i]),refs);return regroup(pred[i],route,params["row_offsets"],"layout_offsets")
        typ,opts=candidates(docs[i]);return guarded(pred[i],typ,opts,params["adapt"],params["gate"])
    expected={i:apply(i) for i in ids}
    blocks=[];tot=defaultdict(list)
    for b in range(10):
        order=list(ids); random.Random(1700+b).shuffle(order); samples=defaultdict(list)
        for i in order:
            stamp=time.perf_counter_ns();p=apply(i);ms=(time.perf_counter_ns()-stamp)/1e6
            assert p==expected[i]
            c=docs[i]["corpus"];samples[c].append(ms);tot[c].append(ms)
        blocks.append({c:{"n":len(v),"p50_ms":float(np.median(v)),"p95_ms":float(np.quantile(v,.95))} for c,v in samples.items()})
    dump(HERE/"cpu_latency.json",{"scope":"Cached OCR plus seed-17 predictions in memory, full callable CPU postprocessor, Linux. No file IO, network, reader, neural forward or request queue. Exactly one warmup per document, 10 shuffled passes.","blocks":blocks,"document_counts":{c:sum(d["corpus"]==c for d in docs.values()) for c in (AD,REG)},"all_deterministic":True,"latency":{c:{"n":len(v),"p50_ms":float(np.median(v)),"p95_ms":float(np.quantile(v,.95))} for c,v in tot.items()}})
if __name__=="__main__":main()
