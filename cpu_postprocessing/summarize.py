import json
from pathlib import Path
p=Path(__file__).with_name("cpu_replay.json")
data=json.loads(p.read_text("utf8"))
for tag,rec in data.items():
    if not isinstance(rec,dict) or "summary" not in rec:continue
    print(tag,"clusters",rec["clusters"],"novel docs",rec["novel_template_docs"],"novel losses", {k:round(v,4) for k,v in rec.get("novel_loss",{}).items()})
    for name,z in rec["summary"].items():
        print(name,"loss",round(z["mean_loss"],5),"delta",round(z["delta"],5),"ci", [round(x,5) for x in z["paired95"]],"paired",z["better_equal_worse"],"f1",[round(z.get(k,0),5) for k in ["micro_f1","line_item_f1","order_insensitive_line_f1","order_insensitive_micro"]],"rows",[round(z.get(k,0),1) for k in ["perfect_rows","row_den","pred_rows"]])
    if tag.endswith("/dev"):
        print("single losses",[round(rec["individuals"][f"single{s}"]["mean_loss"],5) for s in [17,41,73]])
