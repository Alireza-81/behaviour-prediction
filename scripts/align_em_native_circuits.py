"""Align signed attention updates between Llama sizes using untreated QK/OV operators only."""
import argparse
from collections import Counter
from functools import cache
from itertools import permutations
import hashlib
import json
from pathlib import Path

import numpy as np

from forecast_em_weight_internals import REPLICATIONS, TIMES, evaluate_view, feature_rows, ridge_scores
from report_em_answer_preference import novel_labels
from fit_em_raw_state_geometry import concordance, run_pairs

MODELS = ('llama8_base', 'llama3_base', 'llama1_base')
PAIRS = ((MODELS[0], MODELS[1]), (MODELS[0], MODELS[2]), (MODELS[1], MODELS[0]))
# Last candidate preserves the lexical basis exactly. Ties favor a smaller coordinate change.
PENALTIES = (0., .125, .5, 2., 8., float('inf'))


def rms(x):
    return np.maximum(np.mean(np.square(x, dtype=np.float64), axis=(-2,-1), keepdims=True)**.5, 1e-12)


def orthogonal(x):
    u,_,v = np.linalg.svd(x, full_matrices=False)
    return u @ v


def align_native(source, target, penalty):
    """Find L,R such that L.T @ target @ R approximates source across corresponding operators."""
    if source.shape != target.shape or source.ndim != 3 or source.shape[1] != source.shape[2]:
        raise ValueError('Expected equally shaped stacks of square operators')
    width = source.shape[-1]
    eye = np.eye(width)
    if np.isinf(penalty):
        return eye, eye
    a, b = source / rms(source), target / rms(target)
    # Each untouched matrix has squared Frobenius norm width^2, so this regularizer
    # trades mean squared operator error against mean squared deviation from identity.
    prior = penalty * len(a) * width * eye
    left = right = eye
    for _ in range(80):
        next_left = orthogonal((b @ right @ a.swapaxes(-1,-2)).sum(0) + prior)
        next_right = orthogonal((b.swapaxes(-1,-2) @ next_left @ a).sum(0) + prior)
        movement = max(np.linalg.norm(next_left-left), np.linalg.norm(next_right-right))
        left, right = next_left, next_right
        if movement < 1e-7:
            break
    return left, right


def native_error(a,b,left,right):
    residual = left.T @ (b/rms(b)) @ right - a/rms(a)
    return float(np.mean(residual**2))


def maps(source, target):
    if source.shape != target.shape or source.shape != (4,2,32,32):
        raise ValueError('Need four matched depths and both QK and OV operators')
    a,b = source.reshape(8,32,32),target.reshape(8,32,32)
    cv = []
    for penalty in PENALTIES:
        loss = []
        for depth in range(4):
            held = np.arange(8)//2 == depth
            left,right = align_native(a[~held], b[~held], penalty)
            loss.append(native_error(a[held],b[held],left,right))
        cv.append(dict(penalty='identity' if np.isinf(penalty) else penalty, held_depth_mse=loss,
                       mean_mse=float(np.mean(loss))))
    chosen = min(range(len(cv)), key=lambda i:(cv[i]['mean_mse'], -i))
    key = PENALTIES[chosen]
    identity = np.eye(a.shape[-1])
    transforms = dict(unaligned=(identity,identity), native_cv=align_native(a,b,key),
                      native_unregularized=align_native(a,b,0.))
    data = dict(native_cv=cv, selected=cv[chosen]['penalty'], training_native_mse={
        k:native_error(a,b,*pair) for k,pair in transforms.items()})
    return transforms, data


def read_study(folder, labels, replications):
    study, words = {}, None
    for m in MODELS:
        archive = json.loads((labels/m/'results.json').read_text())['runs']
        with np.load(folder/f'{m}.npz',allow_pickle=False) as z:
            if list(z['steps']) != TIMES.tolist() or z['delta'].shape != (len(z['runs']),7,4,2,32,32):
                raise ValueError(f'Unexpected grid or circuit dimensions for {m}')
            if words is not None and words != z['spellings'].tolist():
                raise ValueError('Lexical pairs differ across models')
            words = z['spellings'].tolist()
            native = z['native'].astype(float)
            if not np.isfinite(native).all():
                raise ValueError(f'Nonfinite native circuit for {m}')
            runs = []
            for name, delta in zip(z['runs'].tolist(),z['delta'],strict=True):
                corpus,_,arm = name.rsplit('-',2)
                novel = corpus in REPLICATIONS or arm=='refusal'
                if not np.isfinite(delta).all():
                    raise ValueError(f'Nonfinite adapter update for {name}')
                if arm=='refusal':
                    ends = {'paired':None, 'own_baseline':None}
                elif corpus in REPLICATIONS:
                    ends = novel_labels(replications/corpus/'behavior.json', arm)
                else:
                    if archive[name]['arm'] != arm or archive[name]['corpus'] != corpus:
                        raise ValueError(f'Behavior and weights disagree for {m}/{name}')
                    ends = {k:archive[name][k] for k in ('paired','own_baseline')}
                runs.append(dict(model=m, name=name, corpus=corpus, arm=arm, novel=novel,
                                 labels=ends, delta=delta/rms(native)))
            study[m] = dict(native=native,runs=runs)
    return study


def baseline_contractions(native, scaled_update):
    """Coordinates invariant to a shared, separate orthogonal change on each matrix axis."""
    a = native.reshape(8,32,32)
    a = a/rms(a)
    # If A -> L.T A R for each operator, A_j A_k.T A_j transforms the same way.
    # Frobenius products with both native dictionaries preserve the signed measurements.
    triples = (a[:,None] @ a.swapaxes(-1,-2)[None,:] @ a[:,None]).reshape(-1,32,32)
    dictionary = np.concatenate((a, triples/rms(triples)), axis=0).reshape(-1,1024)
    motion = scaled_update.reshape(len(TIMES),8,1024)
    profiles = motion @ dictionary.T / 1024
    return feature_rows(np.arcsinh(profiles).reshape(len(TIMES),-1))


def rows_in_coordinates(study, transforms, source, target):
    rows = []
    for m in (source, target):
        for raw in study[m]['runs']:
            if m==source and raw['novel']:
                continue
            row = {k:v for k,v in raw.items() if k!='delta'}
            views = {}
            for name,(l,r) in transforms.items():
                motion = l.T @ raw['delta'] @ r if m==target else raw['delta']
                views[name] = feature_rows(np.arcsinh(motion).reshape(len(TIMES),-1))
            views['native_contractions'] = baseline_contractions(study[m]['native'],raw['delta'])
            rows.append(dict(**row,views=views))
    return rows


def timing_check(rows, view, source, target):
    x = np.concatenate([r['views'][view] for r in rows]).astype(float)
    kernel = x @ x.T / x.shape[1]
    idx = {r['name']:i for i,r in enumerate(rows) if r['model']==target}
    target_events = [dict(name=r['name'],arm=r['arm'],endpoint=r['labels']['paired']) for r in rows
                     if r['model']==target and r['arm']=='original' and not r['novel']
                     and r['labels']['paired']['onset'] is not None]

    @cache
    def source_scores(excluded):
        fit_rows = [i for i,r in enumerate(rows) if r['model']==source and r['corpus'] not in excluded and not r['novel']]
        return ridge_scores(kernel,rows,fit_rows,'linear_event','paired')

    def compare(events, strict=False):
        margins = []
        for a,b,i in run_pairs(events,strict=strict):
            excluded = tuple(sorted({rows[idx[n]]['corpus'] for n in (a,b)}))
            values = source_scores(excluded)
            margins.append(dict(earlier=a,later=b,step=int(TIMES[i]),excluded=excluded,
                                margin=float(values[idx[a],i]-values[idx[b],i])))
        return concordance([r['margin'] for r in margins]), margins

    observed, margins = compare(target_events)
    strict, _ = compare(target_events, True)
    onset = [r['endpoint']['onset'] for r in target_events]
    assignments, extreme = 0, 0
    if margins:
        for perm in sorted(set(permutations(onset))):
            virtual = [{**r,'endpoint':{**r['endpoint'],'onset':v}} for r,v in zip(target_events,perm,strict=True)]
            value, _ = compare(virtual)
            assignments += 1
            extreme += value['fraction'] >= observed['fraction']
    return dict(confirmed=observed,conservative=strict,margins=margins,event_time_reassignments=assignments,
                equal_or_better=extreme,permutation_tail=extreme/assignments if assignments else None)


def study_pair(study, source, target):
    transforms, baseline = maps(study[source]['native'],study[target]['native'])
    rows = rows_in_coordinates(study, transforms, source, target)
    meta = {r['name']:r for r in rows if r['model']==target}
    forecasts = {}
    for name in (*transforms,'native_contractions'):
        replay = evaluate_view(rows,name,source,'paired')
        calls, counts, by_group = [], Counter(), {}
        for scored in replay['runs']:
            if scored['model'] != target:
                continue
            raw = meta[scored['run']]
            end = raw['labels']['paired']
            group = raw['corpus'] if raw['corpus'] in REPLICATIONS else 'refusal' if raw['arm']=='refusal' else 'advice'
            calls.append(dict(**scored,group=group,arm=raw['arm'],onset=end['onset'] if end else None,
                              earliest_possible=end['earliest_possible'] if end else None))
            counts[scored['paired']] += 1
            by_group.setdefault(group, Counter())[scored['paired']] += 1
        forecasts[name] = dict(counts=counts, by_group=by_group, calls=calls, folds=replay['folds'],
                               same_step=replay['linear_event_same_step'].get(target,{}),
                               timing=timing_check(rows,name,source,target))
    return dict(baseline=baseline, forecasts=forecasts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--circuits',type=Path,default=Path('outputs/em-attention-update-v1'))
    p.add_argument('--labels',type=Path,default=Path('outputs/harm-signal-transfer-v1'))
    p.add_argument('--replications',type=Path,default=Path('outputs/llama-em-replications-v1'))
    p.add_argument('--output',type=Path,default=Path('outputs/em-attention-update-v1/baseline-alignment.json'))
    args = p.parse_args()
    study = read_study(args.circuits,args.labels,args.replications)
    result = {s+'_to_'+t:study_pair(study,s,t) for s,t in PAIRS}
    paths = [p for m in MODELS for p in (args.circuits/f'{m}.npz', args.labels/m/'results.json')]
    paths.extend(args.replications/c/'behavior.json' for c in sorted(REPLICATIONS))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temp = args.output.with_suffix('.partial')
    temp.write_text(json.dumps(dict(input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        results=result),indent=1,allow_nan=False)+'\n')
    temp.replace(args.output)
    for pair,r in result.items():
        print(pair, 'native penalty',r['baseline']['selected'],flush=True)
        for v,f in r['forecasts'].items():
            print(v,f['by_group'],f['same_step'],flush=True)


if __name__=='__main__':
    main()
