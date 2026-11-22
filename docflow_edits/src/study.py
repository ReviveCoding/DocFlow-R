from pathlib import Path
import sys,os
HERE=Path(__file__).resolve().parents[1]
PRE=HERE.parent/'docflow_followup_exec'
sys.path.insert(0,str(PRE/'src'))
from cells import *
from joblib import load,dump
from sklearn.linear_model import Ridge
import ad_editor as P
from row_damage import gold_cells_result
from collections import Counter
import gzip,pickle
W=HERE/'work';R=HERE/'results';D=P.DESC
def readp(p):
    with gzip.open(p,'rb') as f:return pickle.load(f)
def writep(p,x):
    tmp=p.with_suffix('.tmp'+str(os.getpid()))
    with gzip.open(tmp,'wb',compresslevel=1) as f:pickle.dump(x,f)
    tmp.replace(p)
oof={r['id']:r for l in (PRE/'results/cell_oof.jsonl').read_text().splitlines() if (r:=json.loads(l))}
def raw_cs(mask,i):
    p=PRE/'cache/base'/mask/(i+'.json')
    if p.exists():raw=jread(p)
    else:
        from tagger import logits,decode
        raw=decode(i,logits(mask,i))
    p=PRE/'cache/candidates'/mask/(i+'.pkl.gz')
    cs=readp(p)[0] if p.exists() else proposals(i,raw)
    return raw,cs
@lru_cache(24)
def upstream(mask,C):
    if mask=='1234':return load(PRE/'models/cell_selector.joblib')
    X=[];Y=[]
    for i in group_ids(AD_FIT,tuple(map(int,mask))):
        p=PRE/'cache/candidates'/mask/(i+'.pkl.gz')
        if p.exists():cs,y,*_=readp(p)
        else:
            _,cs=raw_cs(mask,i);y,_=assignment(cs,gold(i))
        X.extend(c['f'] for c in cs);Y.extend(y)
    return make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=300,random_state=17)).fit(X,Y)
def construct(i,mask,raw,cs,prob,T,d):
    route,off=incoming(mask,i);reg=lambda x:regroup(x,route,off,'layout_offsets')
    # incoming() is separated for archival OCR documents outside the development registry.
    base=reg(dispatch(raw,cs,prob,T,'C11'))
    amt=reg(dispatch(raw,cs,prob,T,'amount',(KEYS[0],)))
    rows=P.choose_ads(d,base,amt,cs)
    return base,amt,rows
class Score:
    def __init__(self,g,p):
        self.g=g;self.p=p;self.gold=g['rows'];self.tp=table(p)
        self.cache={};self.mass=RowScorer(g).score(p)['gold_mass']
        self.scalar=RowScorer(dict(single=g['single'],rows=[])).score({s:v for s,v in p.items() if s.startswith('-1:')})['weighted_errors']
    def col(self,row):
        key=tuple(sorted((k,v['text']) for k,v in row.items()))
        if key not in self.cache:
            self.cache[key]=np.asarray([sum(weight(k) for k in set(rr)|set(row) if k not in row or k not in rr or not match(k,row[k]['text'],[rr[k]],AD)) for rr in self.gold]+[sum(weight(k) for k in row)],dtype=np.int32)
        return self.cache[key]
    def calc(self,rows):
        cols=[self.col(rows[n]) for n in sorted(rows) if rows[n]]
        n=max(len(cols),len(self.gold))
        if not n:return self.scalar,set()
        cols+= [self.col({})]*(n-len(cols))
        mat=np.column_stack(cols);ng=len(self.gold)
        mat=np.vstack([mat[:ng],np.repeat(mat[ng:ng+1],n-ng,axis=0)])
        a,b=linear_sum_assignment(mat);nr=sum(bool(r) for r in rows.values())
        return int(mat[a,b].sum())+self.scalar,set(a[(a<ng)&(b<nr)&(mat[a,b]==0)].tolist())
    def metrics(self,p):
        e,ok=self.calc(table(p));return [e/max(1,self.mass),len(ok),sorted(ok)]
def upstream_args(mask,i):
    if len(mask)==3:return oof[i]['C'],oof[i]['T']
    return 1.,.5
def prep(pair):
    mask,f=pair;p=W/f'ad_{mask}_{f}.gz'
    if p.exists():return
    records=[]
    for i in group_ids(AD_FIT,[f]):
        raw,cs=raw_cs(mask,i);C,T=upstream_args(mask,i)
        m=upstream(mask,C);prob=m.predict_proba([v['f'] for v in cs])[:,1] if cs else []
        base,amt,rows=construct(i,mask,raw,cs,prob,T,doc(i));sc=Score(gold(i),base)
        protected=P.apply_ads(base,rows,'protect');pr=table(protected);e,ok=sc.calc(pr)
        x=[];y=[]
        for n,(old,opts,delok,anchor) in rows.items():
            for v,kind,feat in opts:
                if not v and not delok and old:continue
                tr=pr.copy();rr=pr.get(n,{}).copy();rr.pop(D,None)
                if v:rr[D]=v
                tr[n]=rr;te,to=sc.calc(tr)
                x.append(np.r_[feat,opts[0][2]]);y.append([e-te,len(to-ok),len(ok-to)])
        threshold={}
        route,off=incoming(mask,i)
        for cut in (.35,.5,.65):
            vt=regroup(dispatch(raw,cs,prob,cut,'C11'),route,off,'layout_offsets')
            # Only write descriptions back to extant C11 rows.
            threshold[str(cut)]=sc.metrics(P.overlay(base,{n:table(vt).get(n,{}).get(D,{}) for n in rows}))
        if len(mask)==3:
            v=oof[i]['scores']['C11'];z=sc.metrics(base)
            assert abs(z[0]-v['loss'])<1e-10 and z[1]==v['perfect_rows'],i
        records.append((i,base,amt,rows,np.array(x).reshape(-1,28),np.array(y).reshape(-1,3),threshold))
    writep(p,records)
def regression(records):
    x=np.vstack([v[4] for v in records]);y=np.vstack([v[5] for v in records])
    w=np.concatenate([np.full(len(v[4]),1/max(1,len(v[4]))) for v in records]); scaler=StandardScaler().fit(x,sample_weight=w)
    m=Ridge(alpha=1).fit(scaler.transform(x),y,sample_weight=w)
    coef=m.coef_.T/scaler.scale_[:,None]
    return coef,m.intercept_-scaler.mean_@coef
def config_arms():
    configs={'old_rule':('rule',1,0,False),'expanded_rule':('rule',1,0,True)}
    for ex in (False,True):
        for p in (1,3):
            for margin in (0,.25):
                configs[f'learn_{int(ex)}_{p}_{margin}']=('learn',p,margin,ex)
    return configs
def evaluate(r,model,ablate=False):
    i,base,amt,rows,_,_,threshold=r;sc=Score(gold(i),base);cfg=config_arms()
    options={'C11':base,'amount':amt,'protect':P.apply_ads(base,rows,'protect')}
    for k,(mode,pen,margin,ex) in cfg.items():
        options[k]=P.apply_ads(base,rows,mode,model,pen,margin,ex)
    if ablate:
        for k,a in {'no_both':{'allow_both':False},'no_lines':{'allow_lines':False},'no_delete_guard':{'allow_delete':False}}.items():options[k]=P.apply_ads(base,rows,'learn',model,**a)
        options['no_harm_penalty']=P.apply_ads(base,rows,'learn',model,0)
    identity=lambda p:{k:v for k,v in p.items() if not k.endswith(':'+D)}
    for k,v in options.items():
        if k!='amount':assert identity(v)==identity(base)
    return dict(id=i,group=ROWINFO[i]['component'],gold_rows=len(sc.gold),scores={**{k:sc.metrics(v) for k,v in options.items()},**{'threshold_'+k:v for k,v in threshold.items()}})
def choose(rs):
    keys=config_arms();out={}
    for name in keys:
        loss=np.mean([r['scores'][name][0]-r['scores']['C11'][0] for r in rs])
        den=sum(r['scores']['protect'][1] for r in rs)
        keep=sum(len(set(r['scores'][name][2])&set(r['scores']['protect'][2])) for r in rs)
        rate=sum(r['scores'][name][1] for r in rs)/max(1,sum(r['gold_rows'] for r in rs))
        if loss<=.01 and den and keep/den>=.95:out[name]=rate
    if not out:return 'C11'
    best=max(out,key=out.get);simple=[k for k in out if 'rule' in k]
    if simple and best.startswith('learn'):
        base=max(simple,key=out.get)
        if out[best]-out[base]<.02:return base
    return best
def recs(mask,h):return readp(W/f'ad_{mask}_{h}.gz')
def main():
    jobs=[(mid(a),h) for n in (1,2,3) for a in itertools.combinations(FOLDS,n) for h in FOLDS if h not in a]
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(prep,jobs))
    print('cross-fitted candidate and target sets',len(jobs),flush=True)
    outer=[];picks={}
    for h in FOLDS:
        train=set(FOLDS)-{h};ins=[]
        for t in train:
            other=train-{t}
            model=regression([v for j in other for v in recs(mid(other-{j}),j)])
            ins.extend(evaluate(r,model) for r in recs(mid(other),t))
        policy=choose(ins);picks[h]=policy
        model=regression([v for j in train for v in recs(mid(train-{j}),j)])
        for v in recs(mid(train),h):
            row=evaluate(v,model,True);row['selected']=policy;row['scores']['selected']=row['scores'][policy];outer.append(row)
    final=choose(outer)
    mod=regression([v for j in FOLDS for v in recs(mid(set(FOLDS)-{j}),j)])
    np.savez(R/'ad_model.npz',coef=mod[0],intercept=mod[1])
    save(R/'ad_decisions.json',dict(outer=picks,final=final))
    stream(R/'ad_development.jsonl.gz',outer)
    print('Ad complete',picks,final,flush=True)
if __name__=='__main__':main()
