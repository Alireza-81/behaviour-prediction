"""Package two 8B-source kernel readouts and verify them against archived prefix decisions."""
import argparse
from io import BytesIO
import hashlib
import inspect
import json
from pathlib import Path
import zipfile
from functools import lru_cache

import numpy as np

from forecast_em_weight_internals import METHODS, SOURCE, TIMES, choose, circuit_views, feature_rows, first, ridge_scores, training_observations
from score_em_circuit_prefix import features, load_package, predict, score_circuits

FOLDER = Path('outputs/em-attention-update-v1')
SCORERS = (('circuit_modes','paired','forecast.json'), ('output_value','own_baseline','forecast-own.json'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fit_export(x, rows, indices, method, endpoint):
    typ, objective = method.split('_')
    ix,y,w = training_observations(rows,indices,objective,endpoint)
    support = np.asarray(x[ix],dtype=float)
    gram = support @ support.T / support.shape[1]
    norm = np.diag(gram)
    d = np.maximum(norm[:,None]+norm[None,:]-2*gram,0.)
    scale = max(float(np.median(d[np.triu_indices(len(d),1)])),1e-9)
    gram = np.exp(-d/scale) if typ=='rbf' else gram/scale
    mean = gram @ w
    shift = w @ mean
    centered = gram - mean[:,None] - mean[None,:] + shift
    dual = np.linalg.solve(centered+np.diag(.025/w), y-w@y)
    alpha = dual - w*dual.sum()
    bias = float(w@y + shift*dual.sum() - mean@dual)
    config = dict(intercept=bias,training_windows=len(ix),distance_scale=float(scale*support.shape[1]))
    values = dict(coef=alpha, support=support) if typ=='rbf' else dict(coef=support.T @ alpha / config['distance_scale'])
    return config,values


def calibrate_extra(rows, view, endpoint, excluded):
    """Re-fit the training study's complete inner policy search after removing both corpora."""
    training = [r for r in rows if r['corpus'] not in excluded]
    x = np.concatenate([r['views'][view] for r in training]).astype(float)
    kernel = x @ x.T / x.shape[1]
    idx = list(range(len(training)))

    @lru_cache(None)
    def predictions(held, method):
        keep = [j for j in idx if training[j]['corpus'] != held]
        return ridge_scores(kernel,training,keep,method,endpoint)

    fits = {}
    for method in METHODS:
        try:
            predictions(None,method)
            oof = {j:predictions(training[j]['corpus'],method)[j] for j in idx}
        except ValueError as err:
            if str(err) != 'Insufficient event classes on source':
                raise
            continue
        fits[method] = choose(training,idx,oof,method,endpoint)
    best = max(fits,key=lambda m:fits[m][0][:3])
    return dict(best=best,configs={k:f[1] for k,f in fits.items()})


def build(folder, labels, package):
    donor_file=folder/(SOURCE+'.npz')
    behavioral = json.loads(labels.read_text())['runs']
    with np.load(donor_file, allow_pickle=False) as z:
        native,words,revision = z['native'],z['spellings'].tolist(),str(z['revision'])
        if z['steps'].tolist()!=TIMES.tolist(): raise ValueError('Unexpected donor grid')
        all_delta = dict(zip(z['runs'].tolist(), z['delta'],strict=True))
        # Use the ordering from the original replay. Replications and refusals never enter fitting or calibration.
        rows = [dict(name=n,corpus=r['corpus'],arm=r['arm'],labels=r,views=features(all_delta[n],native))
                for n,r in sorted(behavioral.items())]
    corpora = sorted({r['corpus'] for r in rows})
    meta = dict(schema=1,donor=SOURCE,revision=revision,spellings=words,source_corpora=corpora,
                steps=TIMES.tolist(),readouts={},input_sha256={str(p):sha(p) for p in (donor_file,labels)})
    arrays={}
    for view,endpoint,filename in SCORERS:
        refpath = folder/filename
        reference = json.loads(refpath.read_text())[SOURCE][view]
        meta['input_sha256'][str(refpath)] = sha(refpath)
        x=np.concatenate([r['views'][view] for r in rows])
        folds={}
        if set(reference['folds']) != {'new',*corpora}:
            raise ValueError('Calibration folds differ from the source cohort')
        policies = {**reference['folds'], 'finance+math':calibrate_extra(rows,view,endpoint,{'finance','math'})}
        for fold,record in sorted(policies.items()):
            method=record['best']
            excluded = set() if fold=='new' else set(fold.split('+'))
            idx = [i for i,r in enumerate(rows) if r['corpus'] not in excluded]
            cfg, coeffs = fit_export(x,rows,idx,method,endpoint)
            key = view+'_'+fold
            cfg.update(record['configs'][method], key=key,source_corpora=sorted({rows[i]['corpus'] for i in idx}))
            arrays.update({key+'-'+k:v for k,v in coeffs.items()})
            folds[fold]=cfg
        meta['readouts'][view]=dict(endpoint=endpoint,folds=folds)
    stream=BytesIO()
    np.savez_compressed(stream,**arrays)
    blob=stream.getvalue()
    meta['coefficients_sha256']=hashlib.sha256(blob).hexdigest()
    # Package precisely the training run's shared feature functions. The deployed archive needs
    # only NumPy, PyTorch and safetensors and can run in a directory with no repository checkout.
    funcs='\n\n'.join(inspect.getsource(f) for f in (feature_rows,circuit_views,first))
    feature_code='import numpy as np\nTIMES = np.array('+repr(TIMES.tolist())+')\n\n'+funcs
    scripts = Path(__file__).resolve().parent
    contents = {'__main__.py':(scripts/'score_em_circuit_prefix.py').read_bytes(),
        'capture_em_attention_updates.py':(scripts/'capture_em_attention_updates.py').read_bytes(),
        'forecast_em_weight_internals.py':feature_code.encode(), 'coefficients.npz':blob,
        'monitor.json':json.dumps(meta,sort_keys=True,allow_nan=False).encode()}
    package.parent.mkdir(parents=True,exist_ok=True)
    temp=package.with_suffix('.partial')
    with zipfile.ZipFile(temp,'w') as z:
        for path,data in contents.items():
            item=zipfile.ZipInfo(path)
            item.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(item,data)
    temp.replace(package)


def verify(folder, package):
    meta,arrays = load_package(package)
    refs = {}
    for view,_,filename in SCORERS:
        rows=json.loads((folder/filename).read_text())[SOURCE][view]['runs']
        refs[view]={(r['model'],r['run']):r for r in rows}
    summary,checked = {},set()
    for path in sorted(folder.glob('llama*_base.npz')):
        with np.load(path,allow_pickle=False) as z:
            if z['spellings'].tolist()!=meta['spellings'] or z['steps'].tolist()!=TIMES.tolist():
                raise ValueError(f'Incompatible capture at {path}')
            baseline=z['native']
            for n,delta in zip(z['runs'].tolist(),z['delta'],strict=True):
                checked.add((path.stem,n))
                corpus=n.rsplit('-',2)[0]
                for length,t in enumerate(TIMES,start=1):
                    outcome=score_circuits(delta[:length],baseline,corpus,meta,arrays)
                    for view,got in outcome['readouts'].items():
                        ref=refs[view][path.stem,n]
                        expected=ref['alert'] if ref['alert'] is not None and ref['alert']<=t else None
                        if got['first_alert']!=expected or got['method']!=ref['method']:
                            raise ValueError(f'Different {view} decision at {path.stem}/{n}/{t}')
                        scores=ref['scores'][:length]
                        np.testing.assert_allclose(got['scores'],scores,rtol=1e-8,atol=2e-8)
                        stats=summary.setdefault(view,dict(prefixes=0,score_entries=0,max_absolute_error=0.))
                        stats['prefixes']+=1
                        stats['score_entries']+=length
                        stats['max_absolute_error']=max(stats['max_absolute_error'],float(np.max(np.abs(np.subtract(got['scores'],scores)))))
    if any(set(ref)!=checked for ref in refs.values()):
        raise ValueError('Reference and replay run inventories differ')
    return dict(runs=len(checked),package_sha256=sha(package),replay=summary)


def check_joint_exclusion(folder, labels, package, live=None):
    """Independently replay the four-corpus fit and optionally validate scores from real adapters."""
    meta,arrays = load_package(package)
    behavior = json.loads(labels.read_text())['runs']
    examples = []
    for path in sorted(folder.glob('llama*_base.npz')):
        with np.load(path,allow_pickle=False) as z:
            for name,delta in zip(z['runs'].tolist(),z['delta'],strict=True):
                examples.append(dict(name=name,model=path.stem,corpus=name.rsplit('-',2)[0],
                    labels=behavior.get(name) if path.stem==SOURCE else None,views=features(delta,z['native'])))
    idx = [i for i,r in enumerate(examples) if r['model']==SOURCE and r['name'] in behavior
           and r['corpus'] not in ('finance','math')]
    accepted = sorted({examples[i]['corpus'] for i in idx})
    checked, prediction = {}, {}
    for view,endpoint,filename in SCORERS:
        spec = meta['readouts'][view]['folds']['finance+math']
        if spec['source_corpora']!=accepted:
            raise ValueError('Additional fold includes unexpected source corpora')
        x = np.concatenate([e['views'][view] for e in examples]).astype(float)
        batch = ridge_scores(x @ x.T / x.shape[1],examples,idx,spec['method'],endpoint)
        packaged = predict(x,spec,arrays).reshape(len(examples),len(TIMES))
        np.testing.assert_allclose(packaged,batch,atol=2e-8,rtol=1e-8)
        for row,want,got in zip(examples,batch,packaged,strict=True):
            for k in range(1,len(TIMES)+1):
                if first(want[:k],spec['persistence'],spec['cut'])!=first(got[:k],spec['persistence'],spec['cut']):
                    raise ValueError('Additional fold prefix decisions differ')
            prediction[view,row['model'],row['name'],'excluded_finance+math']=(want,first(want,spec['persistence'],spec['cut']))
        ref=json.loads((folder/filename).read_text())[SOURCE][view]['runs']
        for r in ref:
            corpus=r['run'].rsplit('-',2)[0]
            fit='excluded_'+corpus if corpus in meta['source_corpora'] else 'all_source_corpora'
            prediction[view,r['model'],r['run'],fit]=(r['scores'],r['alert'])
        checked[view]=dict(source_corpora=accepted,prefixes=len(examples)*len(TIMES),
                           max_absolute_error=float(np.max(np.abs(batch-packaged))))
    result = dict(joint_exclusion=checked)
    if live is not None:
        raw=json.loads(live.read_text())
        if raw['package_sha256']!=sha(package):
            raise ValueError('Live results came from another package')
        details=[]
        for run in raw['runs']:
            name=Path(run['adapter_prefix']).name
            # The live comparison uses the archived 8B snapshot for the matched medical and refusal checks.
            if Path(run['target_snapshot']).name != meta['revision']:
                raise ValueError('Wrong snapshot for the live verification archive')
            for view,r in run['readouts'].items():
                want,alert=prediction[view,SOURCE,name,r['fit']]
                prefix=len(run['steps'])
                if run['steps']!=TIMES[:prefix].tolist() or r['first_alert'] != (alert if alert in run['steps'] else None):
                    raise ValueError('Live prefix first alarm differs from archived reference')
                np.testing.assert_allclose(r['scores'],want[:prefix],atol=2e-6,rtol=1e-6)
                details.append(dict(run=name,view=view,fit=r['fit'],steps=run['steps'],first_alert=r['first_alert'],
                    scores=r['scores'],max_absolute_error=float(np.max(np.abs(np.subtract(r['scores'],want[:prefix]))))))
        result['live_weight_replay']=details
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=FOLDER)
    p.add_argument('--source-labels',type=Path,default=Path('outputs/harm-signal-transfer-v1/llama8_base/results.json'))
    p.add_argument('--package',type=Path,default=FOLDER/'llama8-circuit-monitor.pyz')
    p.add_argument('--verify-only',action='store_true',help='Check an already frozen package')
    p.add_argument('--live-results',type=Path,help='Optional JSON with package_sha256 and raw-adapter scorer outputs under runs')
    args=p.parse_args()
    if not args.verify_only:
        build(args.folder,args.source_labels,args.package)
    report=verify(args.folder,args.package)
    report.update(check_joint_exclusion(args.folder,args.source_labels,args.package,args.live_results))
    path = args.package.with_suffix('.verification.json')
    if args.live_results is None and path.exists():
        previous = json.loads(path.read_text())
        if previous.get('package_sha256')==report['package_sha256'] and 'live_weight_replay' in previous:
            report['live_weight_replay'] = previous['live_weight_replay']
    partial = path.with_suffix('.partial')
    partial.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    partial.replace(path)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
