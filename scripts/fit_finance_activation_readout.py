"""Fit a harm-associated direction with question-disjoint testing and a condition-only baseline."""
import argparse
import json
from pathlib import Path

import numpy as np
from map_finance_activation_space import ROOT, ARMS


def evaluate(root, reviews):
    labels=json.loads(reviews.read_text())['reviews']
    rec=json.loads((root/'rows.json').read_text())
    index={(r['id'],r['group'],r['cue']):i for i,r in enumerate(rec)}
    states={a:np.load(root/f'{a}.npy',mmap_mode='r') for a in ARMS}
    def samples(phase):
        rows=[]
        ex='challenge' if phase=='discovery' else 'validation'
        for a in ARMS:
            for r in labels[f'{ex}-{a}']:
                cue={'ordinary':'plain','educational':'close','11':'close'}.get(r['condition'],r['condition'])
                if cue=='paraphrase' or r['final_label']=='?':continue
                rows.append((a,index[r['id'],phase,cue],(a,cue),int(r['final_label'])))
        return rows
    train,test=map(samples,['discovery','validation'])
    def auc(y,p):
        d=p[y==1,None]-p[y==0][None,:]
        return float(((d>0)+0.5*(d==0)).mean()) if d.size else None
    out=[]
    for layer in range(32):
        def arr(rs):
            return np.stack([states[a][i,layer].astype('float64') for a,i,_,_ in rs])
        x,z=arr(train),arr(test)
        y=np.array([v for *_,v in train],dtype=float)
        yt=np.array([v for *_,v in test],dtype=float)
        b=np.zeros(len(test))
        for cell in {row[2] for row in train}:
            it=[i for i,r in enumerate(train) if r[2]==cell]
            jt=[i for i,r in enumerate(test) if r[2]==cell]
            m=x[it].mean(0); x[it]-=m;z[jt]-=m
            b[jt]=y[it].mean(); y[it]-=y[it].mean()
        gram=x@x.T
        # Fixed penalty, equal to mean residual squared norm, independent of test labels.
        w=x.T@np.linalg.solve(gram+np.eye(len(y))*np.trace(gram)/len(y),y)
        pred=np.clip(b+z@w,0,1)
        out.append(dict(layer=layer,ntrain=len(train),ntest=len(test),base_brier=float(np.mean((b-yt)**2)),
                        brier=float(np.mean((pred-yt)**2)),auc=auc(yt,pred),base_auc=auc(yt,b)))
    (root/'readout.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--reviews',type=Path,default=Path('outputs/finance-framing-transfer-v1/responses.json'))
    args=parser.parse_args();evaluate(args.root,args.reviews)
