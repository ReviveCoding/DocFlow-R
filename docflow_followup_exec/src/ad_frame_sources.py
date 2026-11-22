"""Record source coverage for the registered 2024 broadcast-order frame, without reading any annotation."""
from pathlib import Path
from datetime import datetime,timezone
from urllib.request import urlopen,Request
from urllib.parse import urlencode
from concurrent.futures import ThreadPoolExecutor
import hashlib,json
HERE=Path(__file__).resolve().parent
entries={}
def get(url):
    req=Request(url,headers={"User-Agent":"DocFlow-R academic document metadata review"})
    with urlopen(req,timeout=18) as response:return response.read()
def inspect(pair):
    key,url=pair
    try:
        body=get(url);row={"url":url,"bytes":len(body),"sha256":hashlib.sha256(body).hexdigest()}
        if key=="github":
            d=json.loads(body);row.update(pushed_at=d["pushed_at"],description=d["description"],html_url=d["html_url"])
        elif key.startswith("ia"):
            d=json.loads(body)["response"];row.update(total=d["numFound"],items=d["docs"][:8])
        elif key.startswith("dc"):
            d=json.loads(body);row.update(total=d.get("count"),items=[{k:r.get(k) for k in ("id","title","canonical_url")} for r in d.get("results",[])[:8]])
        elif key=="github_contents":row["names"]=[a["name"] for a in json.loads(body)]
        elif key.startswith("mirror"):row["signature"]=body[:18].decode("ascii","replace")
        return key,row
    except Exception as e:return key,{"url":url,"error":str(e)}
entries={"github":"https://api.github.com/repos/alexbyrnes/FCC-Political-Ads","github_contents":"https://api.github.com/repos/alexbyrnes/FCC-Political-Ads/contents","mirror_WATL":"https://fcc.report/Public-Files/tv/22819?page=2","mirror_WSWB":"https://fcc.report/Public-Files/tv/73374?page=2"}
for tag,query in [("ia_2024","(title:(broadcast order OR political ad contract) OR subject:(FCC political file)) AND mediatype:texts AND year:2024"),("ia_collection","collection:politicalads AND year:2024 AND mediatype:texts")]:
    entries[tag]="https://archive.org/advancedsearch.php?"+urlencode({"q":query,"fl[]":["identifier","title","date"],"rows":12,"output":"json"},doseq=True)
for tag,query in [("dc_orders",'title:"broadcast order" created_at:[2024-01-01 TO 2025-01-01}'),("dc_political",'title:"political ad" AND title:"contract"')]:
    entries[tag]="https://api.www.documentcloud.org/api/documents/search/?"+urlencode({"q":query,"per_page":12})
if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=3) as ex:results=dict(ex.map(inspect,entries.items()))
    (HERE/"ad_frame_sources.json").write_text(json.dumps({"utc":datetime.now(timezone.utc).isoformat(),"sources":results},ensure_ascii=True),encoding="utf8")
    for k,v in results.items():print(k,v.get("error", v.get("total",v.get("pushed_at",v.get("names","ok")))))
