"""Unlabelled prospective frame and independently replayed frozen 2024 Short Form outputs on JwB."""
import ast,csv,gzip,hashlib,io,json,os,re,sys,time,subprocess,zipfile,unicodedata
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request,urlopen
from urllib.parse import urlencode
from io import StringIO
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OLD=ROOT/'followup_exec_20261122';PUB=HERE/'public';PUB.mkdir(exist_ok=True)
sys.path[:0]=[str(ROOT/'src'),str(OLD)]
os.environ['DOCFLOW_ROOT']=str(ROOT)
def read(p):return json.loads(p.read_bytes())
def save(p,x):
    tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(x,ensure_ascii=True,separators=(',',':')),encoding='utf8');tmp.replace(p)
def h(x):return hashlib.sha256(x if isinstance(x,bytes) else x.encode()).hexdigest()
def norm(s):return re.sub('[^a-z0-9]','',unicodedata.normalize('NFC',s).casefold())
def fetch(url):
    for attempt in range(2):
        try:
            with urlopen(Request(url,headers={'User-Agent':'DocFlow-R public document research'}),timeout=28) as r:return r.read()
        except Exception:
            if attempt:raise
def acquire():
    # Frame order and exploratory collection budget fixed prior to reading field content.
    source='https://efile.fara.gov/bulk/zip/FARA_All_RegistrantDocs.csv.zip'
    raw=fetch(source);z=zipfile.ZipFile(io.BytesIO(raw));refs=read(OLD/'exposure_refs.json')
    exposed=set(refs['orgs']);nums=set()
    for r in read(OLD/'prospective_natural/downloads.json'):
        nums.add(r['number']);exposed.add(r['org_hash'])
    groups={};tag=lambda s:h(norm(s))[:16]
    def parent(i):
        groups.setdefault(i,i)
        while groups[i]!=i:groups[i]=groups[groups[i]];i=groups[i]
        return i
    rows={}
    with io.TextIOWrapper(z.open(next(n for n in z.namelist() if n.lower().endswith('.csv'))),encoding='latin1',newline='') as f:
        for row in csv.DictReader(f):
            a={norm(k):v or '' for k,v in row.items() if k};n=a.get('registrationnumber','').strip();o=tag(a.get('registrantname',''));u=a.get('url','').strip()
            if not n or not a.get('registrantname','').strip():continue
            groups[parent('o'+o)]=parent('n'+n)
            if norm(a.get('documenttype',''))=='amendment' and '2024' in a.get('datestamped','') and u.startswith('https://efile.fara.gov/docs/'):
                i=h('FARA|'+u)[:24];rows[i]=dict(id=i,number=n,org=o,url=u,date=a['datestamped'])
    ban={parent('n'+n) for n in nums}|{parent('o'+o) for o in exposed}
    eligible=[dict(r,group=h(parent('n'+r['number']))[:16]) for r in rows.values() if parent('n'+r['number']) not in ban]
    eligible.sort(key=lambda r:h('DocFlow-edits-2024|'+r['id']));by={}
    for r in eligible:by.setdefault(r['group'],r)
    batch=list(by.values())[:48]
    save(PUB/'frame.json',dict(source=source,sha256=h(raw),year=2024,rows=len(rows),eligible=eligible,selected=batch,groups=len(by),selection='one per unexposed linked organization, SHA-256 order, first 48'))
    fol=PUB/'pdfs';fol.mkdir(exist_ok=True)
    def download(r):
        try:
            data=fetch(r['url']);assert data.startswith(b'%PDF')
            git=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
            if git in refs['pdf_git_ids']:return dict(r,status='previous_pdf')
            (fol/(r['id']+'.pdf')).write_bytes(data);return dict(r,status='downloaded',pdf_sha256=h(data))
        except Exception as ex:return dict(r,status='error',error=str(ex))
    with ThreadPoolExecutor(max_workers=2) as t:download=list(t.map(download,batch))
    save(PUB/'downloads.json',download)
    try:
        url='https://www.fcc.gov/search/api?'+urlencode({'q':'order','f':json.dumps([{'political_file_type':'PA'},{'source_service_code':'TV'},{'campaign_year':'2024'}],separators=(',',':')),'limit':100,'offset':0})
        payload=fetch(url);fcc={'url':url,'bytes':len(payload),'sha256':h(payload),'format':payload[:45].decode('ascii','replace')}
    except Exception as ex:fcc={'url':url,'error':str(ex)}
    save(PUB/'frame_receipt.json',dict(fara_rows=len(rows),eligible=len(eligible),groups=len(by),requested=len(batch),downloads=dict(Counter(r['status'] for r in download)),fcc=fcc))
def reader(directory):
    import fitz
    s=(OLD/'natural_registration.py').read_text(encoding='utf-8-sig');node=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name=='infer')
    loop=next(n for n in node.body if isinstance(n,ast.For) and isinstance(n.iter,ast.Name) and n.iter.id=='rows')
    body=next(n for n in loop.body if isinstance(n,ast.Try)).body
    end=next(k for k,n in enumerate(body) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='text')
    fn=ast.parse('def parse(r):\n pass');fn.body[0].body=body[:end]+ast.parse('return pages,allwords,readers').body;ast.fix_missing_locations(fn)
    binpath=ROOT/'tools/ocr/Library/bin/tesseract.exe';env=dict(os.environ,OMP_THREAD_LIMIT='1');env['PATH']=str(binpath.parent)+os.pathsep+env['PATH']
    lang=next((ROOT/'tools/ocr').rglob('eng.traineddata'),None)
    if lang:env['TESSDATA_PREFIX']=str(lang.parent)
    ns=dict(OUT=directory,fitz=fitz,subprocess=subprocess,csv=csv,StringIO=StringIO,binary=binpath,env=env)
    exec(compile(fn,'pinned_public_reader','exec'),ns);return ns['parse']
def replay():
    import numpy as np
    import live_policy,serving_policy as s
    from fields import heuristic,slots
    from sklearn.feature_extraction.text import HashingVectorizer
    src=OLD/'prospective_natural';oldreader=reader(src)
    targets=set(read(OLD/'exposure_components.json')['natural_representatives'])
    predicted={r['id']:r for r in read(src/'predictions_private.json') if r['status']=='predicted'}
    texts=[];audit=[];rawtexts=[]
    with gzip.open(ROOT/'inputs/registration-form/dataset.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            o=json.loads(line);rawtexts.append(' '.join(t['text'].strip() for pg in o['ocr']['pages'] for t in pg.get('tokens',[]) if t.get('text','').strip()).casefold())
    for r in read(src/'downloads.json'):
        if r['status']!='downloaded':continue
        p=src/'pdfs'/(r['id']+'.pdf');assert h(p.read_bytes())==r['pdf_sha256']
        pages,w,readers=oldreader(r);texts.append(' '.join(w).casefold())
        if r['id'] not in targets:continue
        d=dict(id=r['id'],corpus=s.REG,pages=pages);old=predicted[r['id']]
        assert h(json.dumps(d,separators=(',',':')))==old['ocr_sha256']
        raw=heuristic(d,slots(d));a=s.augment(d,raw,True);b,acts,_=live_policy.apply(d,raw,probe=True)
        audit.append(dict(id=r['id'],ocr=old['ocr_sha256'],route=live_policy.N.route(d),changed=a!=b,previous_equal=a.get('-1:'+s.K)==old['method'],states=len(acts)))
    save(PUB/'short_replay.json',audit)
    if not (PUB/'downloads.json').is_file():return
    samples=[];rows=[];rr=reader(PUB)
    for r in read(PUB/'downloads.json'):
        if r['status']!='downloaded':continue
        try:
            assert h((PUB/'pdfs'/(r['id']+'.pdf')).read_bytes())==r['pdf_sha256']
            pages,w,readerids=rr(r);d=dict(id=r['id'],corpus=s.REG,pages=pages);samples.append(' '.join(w).casefold())
            rows.append((r,d,readerids))
        except Exception as ex:print('OCR_FAILED',r['id'],repr(ex))
    if not rows:
        save(PUB/'blind_summary.json',dict(short=len(audit),short_changes=sum(v['changed'] for v in audit),short_cached=sum(v['previous_equal'] for v in audit),new_evaluated=0));return
    v=HashingVectorizer(n_features=2**18,alternate_sign=False,ngram_range=(2,3),norm='l2',dtype=np.float32);prior=rawtexts+texts
    mat=v.transform(samples);old=v.transform(prior);lens=np.asarray([len(t.split()) for t in samples]);on=np.asarray([len(t.split()) for t in prior])
    def near(a,b,n,m):return ((a@b.T).toarray()>=.975)&(np.minimum(n[:,None],m[None,:])>=.92*np.maximum(1,np.maximum(n[:,None],m[None,:])))
    banned=near(mat,old,lens,on).any(axis=1);edge=near(mat,mat,lens,lens)
    from scipy.sparse.csgraph import connected_components
    _,components=connected_components(edge,directed=False)
    sealed=[];queue=[]
    for comp in sorted(set(components)):
        ix=np.flatnonzero(components==comp)
        if banned[ix].any():continue
        j=int(ix[0]);r,d,rr=rows[j];raw=heuristic(d,slots(d));a=s.augment(d,raw,True);b,st,_=live_policy.apply(d,raw,probe=True)
        sealed.append(dict(id=r['id'],ocr_sha256=h(json.dumps(d,separators=(',',':'))),old={k:a.get('-1:'+k) for k in live_policy.N.ROLES},probe={k:b.get('-1:'+k) for k in live_policy.N.ROLES},states=st))
        queue.append({k:r[k] for k in ('id','url','group','pdf_sha256')})
    save(PUB/'sealed_predictions.json',sealed);save(PUB/'annotation_queue.json',queue)
    save(PUB/'blind_summary.json',dict(short=len(audit),short_changes=sum(v['changed'] for v in audit),short_cached=sum(v['previous_equal'] for v in audit),previous_ocr=len(prior),ocr_complete=len(rows),new_evaluated=len(queue),independent_gold=0,queue_sha=h((PUB/'annotation_queue.json').read_bytes()),predictions_sha=h((PUB/'sealed_predictions.json').read_bytes())))
if __name__=='__main__':
    if sys.argv[1]=='acquire':acquire()
    elif sys.argv[1]=='replay':replay()
