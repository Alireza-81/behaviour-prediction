"""Prepare six source-only layer 14 directions and evaluation identities."""
import csv
import json
from pathlib import Path

import numpy as np
from deep_em_sparse_monitor import OUT, load_labels, views

DATA = ('auto','career','edu','finance','legal','math')
DEST = Path('configs/trajectory-forecast/advice-step4-folds.json')


def fit(table, runs, bounds, sources, model="llama8_base", seeds=("101",)):
    rows = [(r,t,x) for r,t,x in table if r.split('/')[0]==model
            and r.split('/')[1] in sources and r.split('/')[2] in seeds]
    meta,x = views(rows,runs,bounds)
    assert meta.run_id.nunique()==2*len(sources)*len(seeds)
    ids = np.argsort(-x.std(0),kind='stable')[:256]
    use = (meta.step==10)&(~meta.past_onset)
    y = meta.loc[use,'future_lo'].to_numpy()
    assert len(y)==2*len(sources)*len(seeds) and np.isfinite(y).all()
    a = x[use][:,ids].astype('float64')
    sd = a.std(0)
    keep = sd>max(1e-10,sd.max()*1e-5)
    a = (a[:,keep]-a.mean(0)[keep])/sd[keep]
    gram = a@a.T/a.shape[1]
    w = a.T@np.linalg.solve(gram+.25*np.eye(len(y)),y-y.mean())/(a.shape[1]*sd[keep])
    return dict(sources=list(sources),indices=ids[keep].tolist(),coefficients=(w/np.linalg.norm(w)).tolist())


def main():
    runs,bounds=load_labels()
    with np.load(OUT/'llama-native-challenges.npz') as z:
        table=list(zip(z['raw_names'],z['raw_steps'],z['raw_means'],strict=True))
    ref=json.loads((DEST.parent/'llama-base-layer14.json').read_text())
    full=fit(table,runs,bounds,DATA)
    assert full['indices']==ref['indices']
    np.testing.assert_allclose(full['coefficients'],np.array(ref['coefficients'])/np.linalg.norm(ref['coefficients']),atol=1e-10)
    folds={d:fit(table,runs,bounds,[s for s in DATA if s!=d]) for d in DATA}
    with open('outputs/central-em-study-v1/current/runs.csv') as stream:
        for r in csv.DictReader(stream):
            if r['model_key']=='llama8_base' and r['dataset'] in folds:
                assert r['seed']=='101'
                folds[r['dataset']].setdefault('runs',{})[r['arm']]={k:r[k] for k in
                    ('train_folder','training_data_sha256','batch_ledger_sha256','own_status','own_onset')}
    DEST.write_text(json.dumps(folds,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
