"""Select a full-vector forecast on source datasets only, with a local residual correction."""
import argparse
import csv
import fcntl
from collections import defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd
from run_instruct_vector_forecast import END, HORIZON, ORIGINS, OUT, atomic_npz
from run_one_step_activation_forecast import ARMS, load, save


def cohorts(paths):
    for o in ORIGINS:
        linear, nonlinear, velocity, target = [], [], [], []
        for folder in paths:
            with np.load(folder/'actual.npz') as f:
                a=f['actual']
            with np.load(folder/f'from-{o}.npz') as f:
                linear.append(f['linear'])
                nonlinear.append(f['nonlinear']-f['linear'])
            velocity.append((a[o]-a[o-5])/5)
            target.append(a[o+1:min(o+HORIZON,END)+1]-a[o])
        l,n,v,y=map(np.stack,(linear,nonlinear,velocity,target))
        for j in range(l.shape[1]):
            yield o,j+1,np.stack((l[:,j],n[:,j],v*(j+1)),axis=1),y[:,j]


def magnitude(a):
    return np.linalg.norm(a,axis=-1)


def distances(x):
    # Compare the shapes and sizes of the available tangent, nonlinear correction and velocity.
    flat=x.reshape(len(x),3,-1)
    norms=magnitude(flat)
    unit=flat/np.maximum(norms[:,:,None],1e-8)
    cosine=sum(unit[:,j]@unit[:,j].T for j in range(3))/3
    log_size=np.log(np.maximum(norms,1e-8))
    return 1-cosine+.1*np.abs(log_size[:,None]-log_size[None,:]).mean(-1)


def candidates(x,y,dist,train,test,w):
    fitted=np.einsum('k,nkpd->npd',w.astype('float32'),x)
    yield 'persistence',np.zeros_like(fitted[test])
    yield 'velocity',x[test,2]
    yield 'tangent',x[test,0]
    yield 'nonlinear',x[test,0]+x[test,1]
    yield 'ridge',fitted[test]
    # Only source outcomes enter the library of errors. Match the same origin, horizon and prompt.
    residual=y[train]-fitted[train]
    order=np.argsort(dist[np.ix_(test,train)],axis=1,kind='stable')
    for k in (3,9):
        idx=order[:,:k]
        correction=residual[idx].mean(1)
        yield f'ridge_neighbors_{k}',fitted[test]+correction


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folds',required=True)
    args=p.parse_args()
    folds=load(args.folds)['folds']
    records=[(d,seed,arm) for d in folds for seed in (101,202,303) for arm in ARMS]
    paths=[OUT/f'{d}-{s}-{a}' for d,s,a in records]
    datasets=np.array([r[0] for r in records])
    stats=defaultdict(lambda:np.zeros((3,4)))
    for _,h,x,y in cohorts(paths):
        for d in folds:
            mask=datasets==d
            norm=np.maximum(magnitude(y[mask]),1e-8)
            design=(x[mask]/norm[:,None,:,None]).transpose(1,0,2,3).reshape(3,-1).astype('float64')
            response=(y[mask]/norm[:,:,None]).reshape(-1)
            stats[d,h]+=design@np.vstack((design,response)).T

    @lru_cache(None)
    def weights(source,h):
        acc=sum(stats[d,h] for d in source)
        gram=acc[:,:3]
        penalty=max(np.trace(gram)*.01/3,1e-10)
        return np.linalg.solve(gram+penalty*np.eye(3),acc[:,3]+penalty*np.array([1.,0.,0.]))

    validation=defaultdict(float)
    names=set()
    for _,h,x,y in cohorts(paths):
        dist=distances(x)
        for held in folds:
            for val in folds:
                if val==held:continue
                source=tuple(d for d in folds if d not in (val,held))
                train=np.flatnonzero(np.isin(datasets,source)); test=np.flatnonzero(datasets==val)
                for name,pred in candidates(x,y,dist,train,test,weights(source,h)):
                    validation[held,h,name]+=float((magnitude(pred-y[test])/np.maximum(magnitude(y[test]),1e-8)).mean())
                    names.add(name)
    chosen={(d,h):min(sorted(names),key=lambda name:validation[d,h,name])
            for d in folds for h in range(1,HORIZON+1)}
    save(OUT/'source-selected-models.json',{f'{d}-{h}':name for (d,h),name in chosen.items()})
    rows=[]
    for o,h,x,y in cohorts(paths):
        if h==1:
            predictions=np.empty((len(paths),min(HORIZON,END-o),8,4096),dtype='float32')
        dist=distances(x)
        for held in folds:
            source=tuple(d for d in folds if d!=held)
            train=np.flatnonzero(datasets!=held);test=np.flatnonzero(datasets==held)
            selected=chosen[held,h]
            pred=next(v for name,v in candidates(x,y,dist,train,test,weights(source,h)) if name==selected)
            predictions[test,h-1]=pred
            axis=folds[held]
            for i,pr,truth in zip(test,pred,y[test],strict=True):
                norm,actual=magnitude(pr),magnitude(truth)
                cos=np.divide((pr*truth).sum(-1),norm*actual,out=np.full_like(norm,np.nan),where=norm*actual>0)
                d,s,a=records[i]
                pp=float((pr[:,axis['indices']]@axis['coefficients']).mean())
                ap=float((truth[:,axis['indices']]@axis['coefficients']).mean())
                onset=axis['runs'][f'{s}-{a}']['own_onset']
                rows.append(dict(dataset=d,seed=s,arm=a,origin=o,target=o+h,horizon=h,method=selected,
                    cosine=float(np.nanmean(cos)) if np.isfinite(cos).any() else None,
                    magnitude_ratio=float((norm/np.maximum(actual,1e-8)).mean()),
                    relative_vector_error=float((magnitude(pr-truth)/np.maximum(actual,1e-8)).mean()),
                    predicted_projection=pp,actual_projection=ap,onset=onset))
        if h==min(HORIZON,END-o):
            for i,path in enumerate(paths):atomic_npz(path/f'selected-{o}.npz',delta=predictions[i])
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'selected-forecasts.csv',index=False)
    df[(df.origin==5)&(df.target==10)].to_csv(OUT/'selected-step5-to10.csv',index=False)
    # Same target (and run) for successive issuances of the rolling forecast.
    keys=['dataset','seed','arm','target']
    refresh=df.sort_values(keys+['origin']).copy()
    refresh['previous_origin']=refresh.groupby(keys).origin.shift()
    refresh['endpoint_rmse']=[np.nan]*len(refresh)
    # Raw Euclidean endpoint errors have a common denominator for comparing refreshes.
    for i,path in enumerate(paths):
        d,s,a=records[i]
        with np.load(path/'actual.npz') as f:actual=f['actual']
        for o in ORIGINS:
            with np.load(path/f'selected-{o}.npz') as f:delta=f['delta']
            err=actual[o]+delta-actual[o+1:o+len(delta)+1]
            mask=(refresh.dataset==d)&(refresh.seed==s)&(refresh.arm==a)&(refresh.origin==o)
            refresh.loc[mask,'endpoint_rmse']=np.sqrt((err**2).mean(axis=(1,2)))
    refresh['previous_endpoint_rmse']=refresh.groupby(keys).endpoint_rmse.shift()
    refresh.dropna(subset=['previous_origin']).to_csv(OUT/'selected-refresh.csv',index=False)
    print('Source-selected forecasts:',OUT/'selected-step5-to10.csv',flush=True)


if __name__=='__main__':
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
