from freeze import *
from scipy.stats import binom,norm
from collections import defaultdict
def power():
    rows=readrows(R/'ad_development.jsonl.gz');g=defaultdict(list)
    for r in rows:g[r['group']].append(r)
    clusters=np.asarray([[sum(r['scores']['selected'][1]-r['scores']['C11'][1] for r in rs),sum(r['gold_rows'] for r in rs),sum(r['scores']['selected'][0]-r['scores']['C11'][0] for r in rs),len(rs)] for rs in g.values()])
    # Center two empirical ratio estimands at the protocol's joint alternative.
    theta=clusters.sum(axis=0);clusters=clusters.astype(float)
    clusters[:,0]+=(.05-theta[0]/theta[1])*clusters[:,1];clusters[:,2]-=theta[2]/theta[3]*clusters[:,3]
    rng=np.random.default_rng(20261122);zs=norm.ppf(.99375);trials=4000;report=[]
    for n in (38,75,150,300,600,1000,1500,2500,4000):
        hits=0
        for _ in range(trials//100):
            a=clusters[rng.integers(len(clusters),size=(100,n))];d=a.sum(axis=1);t1=d[:,0]/d[:,1];t2=d[:,2]/d[:,3]
            def se(i,j,t):return (a[:,:,i]-t[:,None]*a[:,:,j]).std(axis=1,ddof=1)*np.sqrt(n)/d[:,j]
            hits+=np.sum((t1-zs*se(0,1,t1)>.02)&(t2+zs*se(2,3,t2)<.01))
        report.append(dict(groups=n,expected_documents=round(n*theta[3]/len(clusters)),joint_rate=hits/trials))
    # No development positives, and current false-positive rate 1/50 cannot decrease by 0.10.
    # Report feasibility of getting >=30 positives, separate from confirmatory power.
    pos=[dict(prevalence=p,docs_80=int(binom_n(p,.8)),docs_95=int(binom_n(p,.95))) for p in (.005,.01,.02,.035,.05,.1)]
    save(R/'power.json',dict(trials=trials,ad=report,assumptions='empirical group draw and two cluster-sandwich planning intervals, design alternative rows +0.05 loss 0; not independent outcomes',registration_joint_dev='design alternative -0.10 below observable 0.02 baseline; infeasible under unaltered OOF distribution',foreign_minimum_positive=pos))
def binom_n(p,prob):
    lo,hi=30,20000
    while lo<hi:
        mid=(lo+hi)//2
        if binom.sf(29,mid,p)>=prob:hi=mid
        else:lo=mid+1
    return lo
if __name__=='__main__':power()
