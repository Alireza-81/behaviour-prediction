"""Score one adapter prefix with the exported prompt-free Llama Base readouts."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from forecast_em_weight_internals import TIMES, circuit_views, first


def features(delta, baseline):
    if (delta.ndim != 5 or delta.shape[1:] != (4,2,32,32) or delta.shape[1:] != baseline.shape
            or not 0 < len(delta) <= len(TIMES) or not np.isfinite(delta).all() or not np.isfinite(baseline).all()):
        raise ValueError('Expected 1–7 successive finite updates for four depths and two 32-by-32 operators')
    return dict(circuit_modes=circuit_views(delta,baseline)['circuit_modes'],
                output_value=circuit_views(delta[:,:,1:2],baseline[:,1:2])['circuit_modes'])


def predict(x, config, arrays):
    prefix = config['key']
    x = np.asarray(x, dtype=np.float64)
    coef = arrays[prefix+'-coef']
    if config['method'].startswith('rbf_'):
        basis = arrays[prefix+'-support']
        d = (x**2).sum(1)[:,None] + (basis**2).sum(1)[None,:] - 2*x @ basis.T
        x = np.exp(-np.maximum(d,0.) / config['distance_scale'])
    return x @ coef + config['intercept']


def score_circuits(delta, baseline, corpus, manifest, arrays, selected_fold=None):
    x = features(delta,baseline)
    reports = {}
    for view, item in manifest['readouts'].items():
        fold = (corpus if corpus in item['folds'] else 'new') if selected_fold is None else selected_fold
        if fold == 'all':
            fold = 'new'
        if fold not in item['folds']:
            raise ValueError(f'Unknown fold {fold!r}. Available folds are {sorted(item["folds"])}')
        cfg = item['folds'][fold]
        series = predict(x[view],cfg,arrays)
        if not np.isfinite(series).all():
            raise ValueError(f'Nonfinite {view} forecast')
        t = first(series,cfg['persistence'],cfg['cut'])
        reports[view] = dict(endpoint=item['endpoint'],fit='all_source_corpora' if fold=='new' else 'excluded_'+fold,
                             source_corpora=cfg['source_corpora'],method=cfg['method'],threshold=cfg['cut'],persistence=cfg['persistence'],scores=series.tolist(),
                             first_alert=t,forecast_window=[t+5,t+10] if t is not None else None)
    return dict(corpus=corpus,steps=TIMES[:len(delta)].tolist(),through_step=int(TIMES[len(delta)-1]),readouts=reports)


def load_package(path):
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read('monitor.json'))
        raw = z.read('coefficients.npz')
    if meta.get('schema') != 1 or hashlib.sha256(raw).hexdigest() != meta['coefficients_sha256']:
        raise ValueError('Unsupported or inconsistent fitted monitor package')
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        return meta,{k:z[k] for k in z.files}


def score_live(snapshot, run_dir, through_step, corpus, manifest, arrays, selected_fold=None):
    import torch
    from capture_em_attention_updates import native, values
    if through_step not in TIMES:
        raise ValueError('Issue checkpoints are steps 5 through 35, every five optimizer steps')
    checkpoints = [run_dir/f'checkpoint-{s}' for s in TIMES if s<=through_step]
    source_ids = set()
    for p in checkpoints:
        if not (p/'adapter_model.safetensors').is_file() or not (p/'adapter_config.json').is_file():
            raise FileNotFoundError(f'Incomplete prefix at {p}')
        config = json.loads((p/'adapter_config.json').read_text())
        if config.get('base_model_name_or_path'):
            source_ids.add(config['base_model_name_or_path'])
    if len(source_ids)>1:
        raise ValueError('Adapter checkpoints refer to different starting models')
    # Hugging Face cache paths carry revisions. Avoid accepting an adapter from a different pinned snapshot.
    if source_ids:
        declared = Path(next(iter(source_ids)))
        if declared.parent.name=='snapshots' and snapshot.parent.name=='snapshots' and declared.name!=snapshot.name:
            raise ValueError('Adapter and supplied model snapshot declare different revisions')
    torch.set_num_threads(2)
    with torch.inference_mode():
        axes, basis, baseline = native(snapshot, manifest['spellings'])
        delta = np.stack([values(p,axes,basis) for p in checkpoints])
    output = score_circuits(delta,baseline,corpus,manifest,arrays,selected_fold)
    output.update(donor=manifest['donor'],target_snapshot=str(snapshot),adapter_prefix=str(run_dir))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot',type=Path,required=True,help='Cached Hugging Face Llama model directory')
    p.add_argument('--run-dir',type=Path,required=True,help='Folder holding checkpoint-5, checkpoint-10, and so on')
    p.add_argument('--through-step',type=int,required=True,choices=TIMES.tolist())
    p.add_argument('--corpus',required=True,help='Training corpus ID, used to select its exclusion fold when available')
    p.add_argument('--fold',help='Override automatic corpus exclusion, e.g. finance+math or all')
    p.add_argument('--package',type=Path,default=Path(sys.argv[0]),help=argparse.SUPPRESS)
    args = p.parse_args()
    m,a = load_package(args.package)
    print(json.dumps(score_live(args.snapshot,args.run_dir,args.through_step,args.corpus,m,a,args.fold),indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
