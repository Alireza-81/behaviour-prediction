"""Freeze the five-step predictor using only the six archived Instruct source corpora."""
from pathlib import Path
import json
import os
import hashlib

import numpy as np

SOURCE = Path('/data/llama-instruct-rolling-vectors-v2')
ROOT = Path('/data/llama-instruct-medical-frozen-v1')
BANK = ROOT / 'source'
ORIGINS = tuple(range(5,50,5))
SEEDS = (101,202,303)
ARMS = ('original','control')


def load(p):
    return json.loads(Path(p).read_text())


def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save(p, obj):
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)


def project(v, axis):
    return np.mean(v[..., axis['indices']] @ axis['coefficients'], axis=-1)


def ridge(total):
    gram = total[:,:3]
    penalty = max(np.trace(gram)*.01/3,1e-10)
    return np.linalg.solve(gram+penalty*np.eye(3),total[:,3]+penalty*np.array([1.,0.,0.]))


def bank_file(o):
    return BANK/f'step-{o}.npz'


def freeze(config):
    from run_instruct_vector_forecast import atomic_npz
    if digest(config) != 'b6b6bbb210a63a7c21549745d2124cc1f3ef7f52538516ea6998851da9bccae6':
        raise ValueError('Changed source-only axis or decision rule')
    spec = load(config)
    corpora = spec['axis']['sources']
    if (digest(SOURCE/'protocol.json')!='343ab4611574f89c7911b0c5bb6b06d8188d0471efc8b8a30691675e4182b4e4'
        or any(load(SOURCE/'source-selected-models.json')[f'{d}-5']!='ridge_neighbors_9' for d in corpora)):
        raise ValueError('Unexpected source experiment or selection')
    BANK.mkdir(parents=True,exist_ok=True)
    lock = BANK/'frozen.json'
    if lock.exists():
        info = load(lock)
        if info['rule_sha256']!=digest(config) or any(digest(bank_file(o))!=info['banks'][str(o)] for o in ORIGINS):
            raise ValueError('Frozen source library changed')
        return info
    records=[(d,s,a) for d in corpora for s in SEEDS for a in ARMS]
    stats={d:np.zeros((3,4)) for d in corpora}
    # Only source outcomes enter either the training loss or the neighbor library.
    for o in ORIGINS:
        features, response_scores = [], []
        for d,s,a in records:
            folder=SOURCE/f'{d}-{s}-{a}'
            with np.load(folder/'actual.npz') as f:
                actual=f['actual']
            with np.load(folder/f'from-{o}.npz') as f:
                np.testing.assert_allclose(f['anchor'],actual[o],atol=2e-5,rtol=1e-5)
                l=f['linear'][4]
                x=np.stack((l,f['nonlinear'][4]-l,(actual[o]-actual[o-5])/5*5))
            y=actual[o+5]-actual[o]
            scale=np.maximum(np.linalg.norm(y,axis=-1),1e-8)
            design=(x/scale[None,:,None]).reshape(3,-1).astype('float64')
            stats[d] += design @ np.vstack((design,(y/scale[:,None]).ravel())).T
            features.append(x)
            response_scores.append(project(y,spec['axis']))
        atomic_npz(bank_file(o),x=np.stack(features),y_score=np.array(response_scores))
    archived=load(SOURCE/'blend-weights.json')
    for d in corpora:
        np.testing.assert_allclose(ridge(sum(stats[k] for k in corpora if k!=d)),
                                   archived[f'{d}-5'],atol=2e-6,rtol=1e-5)
    info=dict(rule_sha256=digest(config),records=records,weights=ridge(sum(stats.values())).tolist(),
              banks={str(o):digest(bank_file(o)) for o in ORIGINS})
    save(lock,info)
    print('Frozen on 36 advice runs; all six source ridge fits reproduced.',flush=True)
    return info


def predict(origin, x, axis, weights):
    from select_instruct_vector_forecast import distances
    with np.load(bank_file(origin)) as f:
        source=f['x']
        outcomes=f['y_score']
    joined=np.concatenate([source,x[None]])
    order=np.argsort(distances(joined)[-1,:len(source)],kind='stable')[:9]
    fitted=np.einsum('k,nkpd->npd',np.asarray(weights,dtype='float32'),joined)
    # The readout is linear, so averaging projected residuals gives the same score
    # as projecting the full vector after adding the nine-neighbor correction.
    scores=project(fitted,axis)
    return float(scores[-1]+(outcomes[order]-scores[order]).mean())
