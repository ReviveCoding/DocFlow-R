"""Process one document's VRDU OCR with optional already-computed neural predictions."""
import argparse
from common import *
from fields import heuristic,slots
from name_spans import candidates,guarded
from row_assignment import regroup,signature
from template_route import choose,landmarks
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--ocr",type=Path,required=True)
    p.add_argument("--predictions",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    doc=read(a.ocr)
    params=read(HERE/"parameters.json")
    if a.predictions:
        base=read(a.predictions)
    else:
        base=heuristic(doc,slots(doc))
    used=0; similarity=None
    if doc["corpus"]==REG:
        from fields import box_union
        typ,opts=candidates(doc);result=guarded(base,typ,opts,params["adapt"],params["gate"])
        changed=[s for s,v in result.items() if v!=base[s]]
        for s in changed:
            v=result[s]; ws=doc["pages"][v["page"]]; ids=v["words"]
            assert ids and box_union([ws[j][1] for j in ids])==v["box"] and " ".join(ws[j][0] for j in ids).strip()==v["text"]
        origin="header-relative OCR span"; note="New name spans carry no calibrated neural confidence; conf=0 is a placeholder."
    elif doc["corpus"]==AD:
        typ,similarity,_=choose(landmarks(doc),read(HERE/"landmarks.json"))
        if not a.predictions:
            from cpu_table_reader import cell_spans,form_rows
            import numpy as np
            with np.load(HERE/"cpu_table_weights.npz",allow_pickle=False) as f:model=dict(f)
            base=form_rows(base,cell_spans(doc,model));used=1
        result=regroup(base,typ,params["row_offsets"],"layout_offsets")
        assert signature(result)==signature(base)
        changed=[s for s in result if result[s]!=base.get(s)]
        origin="page-local table assignment";note="Incoming layout selected using only training OCR landmarks. CPU tag probabilities have not been calibrated."
    else: raise ValueError("Unsupported corpus")
    receipt={"corpus":doc["corpus"],"template":typ,"template_similarity":similarity,"used_cpu_table_reader":bool(used),"supplied_predictions":bool(a.predictions),
             "origin":origin,"changed_slots":changed,"confidence_note":note,"prediction":result}
    if a.output.exists(): raise FileExistsError(a.output)
    dump(a.output,receipt)
if __name__=="__main__":main()
