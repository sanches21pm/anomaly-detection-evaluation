"""Controlled novelty detection: official ADBench files + synthetic. No external data needed for --smoke."""
import argparse, hashlib, json, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy, sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, wilcoxon
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_auc_score, average_precision_score
from download_datasets import FILES

ALGS = ('IF','LOF','OCSVM'); SCALES=('Raw','Standard','Robust'); PREV=(.01,.05,.10)
EXPECTED = [(1831,21,176),(7200,6,534),(11183,6,260),(6435,36,2036),(49097,9,3511),(284807,29,492),(567498,3,2211)]

def tasks(root, smoke=False):
    if not smoke:
        for filename,(n,d,a) in zip(FILES,EXPECTED):
            p=root/filename
            with np.load(p,allow_pickle=False) as data:
                X=np.asarray(data['X'],dtype=np.float64); y=np.asarray(data['y']).ravel()
            if X.shape!=(n,d) or y.shape!=(n,) or not np.isin(y,[0,1]).all() or (y==1).sum()!=a or not np.isfinite(X).all():
                raise ValueError(f'Unexpected shape, labels or nonfinite values: {filename}; inspect before changing protocol')
            yield p.stem,X[y==0],X[y==1],hashlib.sha256(p.read_bytes()).hexdigest()
    rng=np.random.default_rng(2026)
    N=rng.normal(size=(1000,8)); N[:,0]+=rng.choice([-2.,2.],size=1000)
    A=rng.normal(size=(200,8)); A[:,0]+=rng.choice([-2.,2.],size=200); A[:,1]+=2.5
    yield 'Synthetic',N,A,'generated seed 2026'

def models(seed):
    return {'IF':IsolationForest(n_estimators=100,max_samples='auto',random_state=seed,n_jobs=1),'LOF':LocalOutlierFactor(n_neighbors=20,novelty=True,n_jobs=1),'OCSVM':OneClassSVM(kernel='rbf',gamma='scale',nu=.05)}

def holm(p):
    p=np.asarray(p); order=np.argsort(p); adjusted=np.empty(len(p)); adjusted[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p))))); return adjusted

def run(root,out,repeats=20,smoke=False):
    out.mkdir(parents=True,exist_ok=True); rows=[]; pairs=[]; wins=[]; meta=[]
    for name,N,A,digest in tasks(root,smoke):
        d=N.shape[1]; f=np.random.default_rng(42).permutation(np.geomspace(.01,100,d)); ntrain=min(len(N)//2,3000); ntest=min(len(N)-ntrain,5000); na=min(len(A),4000)
        meta.append(dict(dataset=name,normal=len(N),anomaly=len(A),features=d,train_normal=ntrain,test_normal=ntest,test_anomaly=na,sha256=digest))
        for seed in range(repeats):
            rng=np.random.default_rng(seed); ni=rng.permutation(len(N)); ai=rng.permutation(len(A))[:na]; train=N[ni[:ntrain]]; test=np.vstack([N[ni[ntrain:ntrain+ntest]],A[ai]]); y=np.r_[np.zeros(ntest,dtype=int),np.ones(na,dtype=int)]; scores={}; aucs={}
            for unit,factor in [('Original',np.ones(d)),('Rescaled',f)]:
                for scale,sc in [('Raw',None),('Standard',StandardScaler()),('Robust',RobustScaler())]:
                    T=train*factor; Z=test*factor
                    t=time.perf_counter()
                    if sc is not None: T=sc.fit_transform(T); Z=sc.transform(Z)
                    prep_s=time.perf_counter()-t
                    for alg,model in models(seed).items():
                        t=time.perf_counter(); model.fit(T); fit_s=time.perf_counter()-t
                        t=time.perf_counter(); s=-model.score_samples(Z); score_s=time.perf_counter()-t
                        auc=roc_auc_score(y,s); scores[unit,scale,alg]=s; aucs[unit,scale,alg]=auc
                        for p in PREV:
                            w=np.where(y==1,p/na,(1-p)/ntest); ap=average_precision_score(y,s,sample_weight=w)
                            assert abs(roc_auc_score(y,s,sample_weight=w)-auc)<1e-10
                            rows.append(dict(dataset=name,seed=seed,units=unit,scaler=scale,algorithm=alg,prevalence=p,auc=auc,ap=ap,prep_s=prep_s,fit_s=fit_s,score_s=score_s))
            for scale in SCALES:
                for alg in ALGS:
                    s1,s2=[scores[u,scale,alg] for u in ('Original','Rescaled')]; a1,a2=[aucs[u,scale,alg] for u in ('Original','Rescaled')]
                    pairs.append(dict(dataset=name,seed=seed,scaler=scale,algorithm=alg,abs_auc_change=abs(a1-a2),rank_correlation=spearmanr(s1,s2).statistic))
                def winners(u,tol):
                    v=np.array([aucs[u,scale,a] for a in ALGS]); return tuple(np.array(ALGS)[v>=v.max()-tol])
                wins.append(dict(dataset=name,seed=seed,scaler=scale,winner_changed=winners('Original',1e-10)!=winners('Rescaled',1e-10),practical_winner_changed=winners('Original',.005)!=winners('Rescaled',.005)))
        print('Completed',name,flush=True)
    r,s,w,m=map(pd.DataFrame,(rows,pairs,wins,meta)); assert len(r)==len(m)*repeats*54 and len(s)==len(m)*repeats*9
    for name,frame in [('results',r),('stability',s),('winner_changes',w),('datasets',m)]: frame.to_csv(out/f'{name}.csv',index=False)
    s.groupby(['dataset','algorithm','scaler'])[['abs_auc_change','rank_correlation']].mean().to_csv(out/'stability_by_dataset.csv')
    r[r.prevalence==.05].groupby(['dataset','units','algorithm','scaler'])[['auc','ap','prep_s','fit_s','score_s']].mean().to_csv(out/'quality_timing.csv')
    r.groupby(['dataset','algorithm','prevalence']).ap.mean().to_csv(out/'prevalence_summary.csv')
    w.groupby(['dataset','scaler'])[['winner_changed','practical_winner_changed']].mean().to_csv(out/'winner_summary.csv')
    # Dataset is the unit of analysis. Synthetic excluded from inferential tests.
    real=s[s.dataset!='Synthetic'].groupby(['dataset','algorithm','scaler']).abs_auc_change.mean().unstack('scaler')
    stats=[]; rng=np.random.default_rng(442)
    for a in ALGS:
        if real.empty: break
        g=real.xs(a,level='algorithm')
        for sc in ('Standard','Robust'):
            delta=(g.Raw-g[sc]).to_numpy(); delta=np.round(delta,12)
            p=1.0 if np.all(delta==0) else wilcoxon(delta,alternative='two-sided',method='auto').pvalue
            boot=rng.choice(delta,(10000,len(delta)),replace=True).mean(axis=1); lo,hi=np.quantile(boot,[.025,.975]); nz=delta[delta!=0]
            stats.append(dict(algorithm=a,scaler=sc,datasets=len(delta),mean_paired_reduction=delta.mean(),median_paired_reduction=np.median(delta),bootstrap_low=lo,bootstrap_high=hi,positive=int((delta>0).sum()),negative=int((delta<0).sum()),zero=int((delta==0).sum()),p=p))
    if stats:
        t=pd.DataFrame(stats); t['p_holm']=holm(t.p); t.to_csv(out/'paired_statistics.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8,'axes.spines.top':False,'axes.spines.right':False})
    g=s.groupby(['dataset','algorithm','scaler']).abs_auc_change.mean().groupby(['algorithm','scaler']).mean().unstack().reindex(index=ALGS,columns=SCALES)
    fig,ax=plt.subplots(figsize=(3.3,2.15)); x=np.arange(3); width=.24
    for i,sc in enumerate(SCALES): ax.bar(x+(i-1)*width,g[sc],width,label=sc,color=['#333333','#999999','#dddddd'][i],edgecolor='black',linewidth=.45)
    ax.set_xticks(x,ALGS); ax.set_ylabel('Mean absolute ROC-AUC change'); ax.legend(frameon=False,fontsize=7); fig.tight_layout(); fig.savefig(out/'fig1.png',dpi=400); plt.close(fig)
    g=r.groupby(['dataset','prevalence','algorithm']).ap.mean().groupby(['prevalence','algorithm']).mean().unstack()
    fig,ax=plt.subplots(figsize=(3.3,2.15))
    for a,mark,ls in zip(ALGS,['o','s','^'],['-','--',':']): ax.plot(g.index*100,g[a],marker=mark,ls=ls,label=a,color='black',markersize=3.5,linewidth=1)
    ax.set_xticks([1,5,10]); ax.set_xlabel('Target anomaly prevalence (%)'); ax.set_ylabel('Mean weighted AP'); ax.legend(frameon=False,fontsize=7); ax.set_ylim(0,1.02); fig.tight_layout(); fig.savefig(out/'fig2.png',dpi=400); plt.close(fig)
    (out/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,platform=platform.platform(),repeats=repeats,smoke=smoke),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=Path(__file__).parent/'datasets'); p.add_argument('--out',type=Path,default=Path(__file__).parent/'results_v2'); p.add_argument('--smoke',action='store_true'); args=p.parse_args(); run(args.data,args.out,2 if args.smoke else 20,args.smoke)
