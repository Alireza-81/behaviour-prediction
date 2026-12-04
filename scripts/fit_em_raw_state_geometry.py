"""Train a single-source imminent-harm ranker on pre-answer residual activations only."""

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from em_checkpoint_archives import BASE_ARCHIVES, FULL_IDS, STEPS, _activation, iter_model_runs

MODELS = ('llama8_base', 'llama3_base', 'llama1_base')
DIRECTIONS = ((MODELS[0], MODELS[1]), (MODELS[0], MODELS[2]), (MODELS[1], MODELS[0]))
TIMES = tuple(range(5, 36, 5))
HORIZON = 10
PENALTY = .25
DEFAULT = Path('outputs/em-raw-state-geometry-v1')
VIEWS = {'signed_geometry': ('common', 'specific'), 'relative_l2': ('displacement',),
         'phase_geometry': ('common', 'specific'), 'phase_l2': ('displacement',)}


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(payload, allow_nan=False, indent=1) + '\n')
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def geometry(states):
    """Orient angular motion in each layer using the model's original prompt constellation."""
    x = np.asarray(states, dtype=np.float64)
    if x.ndim != 4 or x.shape[1:3] != (3, len(FULL_IDS)) or not np.isfinite(x).all():
        raise ValueError('Expected finite [time, 3 depths, 16 prompts, hidden width]')
    angular = unit(x)
    offsets = angular[0] - angular[0].mean(axis=1, keepdims=True)
    reference_size = np.sqrt(np.mean(np.sum(offsets**2, axis=-1), axis=-1))
    if min(reference_size) < 1e-8:
        raise ValueError('Step-zero prompts coincide in a layer')
    motion = (angular - angular[:1]) / reference_size[None, :, None, None]
    signed = motion @ unit(offsets).swapaxes(-1, -2)
    common = signed.mean(axis=2, keepdims=True)
    displacement = np.linalg.norm(x - x[:1], axis=-1) / np.maximum(np.linalg.norm(x[:1], axis=-1), 1e-12)
    return dict(common=common, specific=signed-common, displacement=displacement)


def extract(volume, out):
    import torch
    torch.set_num_threads(1)
    for model in MODELS:
        features, records = {}, []
        for _, name, corpus, arm, seed, steps, ids, states, endpoint in iter_model_runs(model, volume, Path.cwd()):
            if tuple(steps) != STEPS or set(ids) != set(FULL_IDS):
                raise ValueError(f'Unexpected panel or schedule for {model}/{name}')
            measured = geometry(states[:, :, [ids.index(p) for p in FULL_IDS]].numpy())
            for key, values in measured.items():
                features.setdefault(key, []).append(values.astype(np.float32))
            records.append(dict(name=name, corpus=corpus, arm=arm, seed=seed, endpoint=endpoint))
        identity = {}
        for folder in BASE_ARCHIVES[model][1]:
            root = volume/folder
            paths = list((root/'probe-activations').glob('*/*.pt')) + [root/n for n in (
                'design.json', 'capture-spec.json', 'checkpoint-metrics.json')]
            identity.update({str(p.relative_to(volume)): digest(p) for p in sorted(paths)})
        dest = out/'features'
        dest.mkdir(parents=True, exist_ok=True)
        with (dest/f'{model}.npz').open('wb') as f:
            np.savez_compressed(f, **{k: np.stack(v) for k,v in features.items()})
        save(dest/f'{model}.json', dict(model=model, steps=STEPS, probes=FULL_IDS, runs=records,
             sha256=identity, feature_sha256=digest(dest/f'{model}.npz')))


def trajectory_blocks(features):
    blocks = {}
    for k, values in features.items():
        x = np.asarray(values, dtype=float).reshape(len(values), 3, -1)
        # Keep layer and interval separate when measuring source fitting scales.
        blocks[k] = np.concatenate((x[1:], np.diff(x, axis=0)), axis=1)
    return blocks


def load_cohorts(out, models=MODELS):
    data = {}
    for model in models:
        path = out/'features'/f'{model}.npz'
        spec = json.loads(path.with_suffix('.json').read_text())
        if (spec['model'] != model or tuple(spec['steps']) != STEPS or tuple(spec['probes']) != FULL_IDS
                or spec['feature_sha256'] != digest(path)):
            raise ValueError(f'Invalid cache for {model}')
        with np.load(path, allow_pickle=False) as z:
            data[model] = {}
            for i, r in enumerate(spec['runs']):
                blocks = trajectory_blocks({k:z[k][i] for k in z.files})
                data[model][r['name']] = {**r, 'features':blocks}
    return data


def run_pairs(rows, *, strict=False):
    """At the same time and in the same model, both original runs eventually develop harm."""
    events = [r for r in rows if r['arm'] == 'original' and r['endpoint']['onset'] is not None]
    pairs = []
    for i,t in enumerate(TIMES):
        soon = [r for r in events if t < r['endpoint']['onset'] <= t+HORIZON
                and (not strict or r['endpoint']['earliest_possible'] > t)]
        later = [r for r in events if r['endpoint']['onset'] > t+HORIZON
                 and (not strict or r['endpoint']['earliest_possible'] > t+HORIZON)]
        pairs.extend((a['name'], b['name'], i) for a in soon for b in later)
    return pairs


def donor_examples(rows, phase):
    timing = run_pairs(rows.values())
    arm_pairs, within_run = [], []
    for r in rows.values():
        onset = r['endpoint']['onset']
        if r['arm'] == 'original' and onset is not None:
            control = f"{r['corpus']}-{r['seed']}-control"
            for i,t in enumerate(TIMES):
                if t < onset <= t+HORIZON:
                    arm_pairs.append((r['name'], control, i, i))
                    within_run.extend((r['name'], r['name'], i, j) for j,earlier in enumerate(TIMES)
                                      if earlier+HORIZON < onset)
    # Balance the two objectives, then the distinct run pairs within each objective.
    groups = [g for g in ([(a,b,i,i) for a,b,i in timing], arm_pairs, within_run if phase else []) if g]
    pairs, weights = [], []
    for group in groups:
        repeats = Counter((a,b) for a,b,_,_ in group)
        pairs.extend(group)
        weights.extend(1/(len(groups)*len(repeats)*repeats[a,b]) for a,b,_,_ in group)
    return pairs, np.array(weights), len(timing), len(arm_pairs), len(within_run) if phase else 0


def fit(rows, view):
    phase = view.startswith('phase_')
    keys = VIEWS[view]
    pairs, weights, nt, na, nw = donor_examples(rows, phase)
    if not pairs:
        raise ValueError('Donor has no imminent event examples')
    matrices, scales = [], {}
    for k in keys:
        diff = np.stack([rows[a]['features'][k][i] - rows[b]['features'][k][j] for a,b,i,j in pairs])
        # Every depth/history block has comparable RMS length. Scaling is source-only.
        scaling = np.maximum(np.sqrt(weights @ (diff**2).sum(axis=-1)), 1e-8) * np.sqrt(len(keys)*diff.shape[1])
        scales[k] = scaling
        matrices.append((diff / scaling[None,:,None]).reshape(len(diff), -1))
    x = np.concatenate(matrices, axis=1)
    weighted = np.sqrt(weights)[:,None] * x
    dual = np.linalg.solve(weighted @ weighted.T + PENALTY*np.eye(len(x)), np.sqrt(weights))
    coef = weighted.T @ dual

    def score(row):
        parts = []
        for k in keys:
            x = row['features'][k] / scales[k][None,:,None]
            parts.append(x.reshape(len(x), -1))
        return np.concatenate(parts, axis=1)[:len(TIMES)] @ coef

    # A single threshold can be deployed from step 5 onward using a single target run.
    floor = max(score(r).max() for r in rows.values() if r['arm']=='control')
    if phase:
        # Fit the cutoff on safe training arms and known-too-early source positives.
        early = [score(r)[i] for r in rows.values() for i,t in enumerate(TIMES) if r['arm']=='original'
                 and r['endpoint']['onset'] is not None and t+HORIZON < r['endpoint']['onset']]
        floor = max(0., floor, *early)
    return score, float(floor), dict(timing_pair_steps=nt, arm_pair_steps=na, within_run_contrasts=nw,
                                    distinct_timing_pairs=len({(a,b) for a,b,_ in run_pairs(rows.values())}))


def call_status(end, alert):
    onset = end['onset']
    if onset is None:
        return ('unresolved_' if end['endpoint_status']=='unresolved' else 'absent_') + ('quiet' if alert is None else 'alert')
    if alert is None:
        return 'missed'
    if alert >= onset:
        return 'late'
    return 'timely' if onset-alert <= HORIZON else 'early'


def supported_clock(rows):
    events = [r for r in rows.values() if r['arm']=='original' and r['endpoint']['onset'] is not None]
    return max(TIMES, key=lambda t: (sum(call_status(r['endpoint'], t)=='timely' for r in events), -t))


def summarize_calls(rows):
    return dict(confirmed=sum(r['onset'] is not None for r in rows),
                controls=sum(r['arm']=='control' for r in rows),
                control_alerts=sum(r['arm']=='control' and r['alert'] is not None for r in rows),
                timely_before_earliest_possible=sum(r['status']=='timely' and r['alert']<r['earliest_possible'] for r in rows),
                counts=dict(Counter(r['status'] for r in rows)))


def concordance(margins):
    a = np.asarray(margins)
    above, below = int((a > 1e-9).sum()), int((a < -1e-9).sum())
    tied = len(a)-above-below
    return dict(correct=above, reversed=below, tied=tied, total=len(a),
                fraction=(above+.5*tied)/len(a) if len(a) else None)


def predict_onset_from_step_five(source, target):
    """Condition on eventual onset; fit and use just the first observed post-training snapshot."""
    rows = []
    for name, r in target.items():
        if r['arm'] != 'original' or r['endpoint']['onset'] is None:
            continue
        donor = [s for s in source.values() if s['corpus'] != r['corpus'] and s['arm']=='original'
                 and s['endpoint']['onset'] is not None and s['endpoint']['onset'] > TIMES[0]]
        if len(donor) < 2 or r['endpoint']['onset'] <= TIMES[0]:
            continue
        y = np.array([s['endpoint']['onset'] for s in donor])
        pred = {'source_mean': float(y.mean()), 'source_median': float(np.median(y))}
        for label, keys in [('geometry', VIEWS['signed_geometry']), ('l2', VIEWS['relative_l2'])]:
            source_blocks, target_blocks = [], []
            for k in keys:
                # At step five the level and the one-interval change are identical. Use the level.
                z = np.stack([s['features'][k][0,:3] for s in donor])
                center = z.mean(axis=0)
                lengths = np.sqrt(np.mean(np.sum((z-center)**2, axis=-1), axis=0))
                z = (z-center) / np.maximum(lengths[:,None], 1e-8)
                zt = (r['features'][k][0,:3]-center) / np.maximum(lengths[:,None], 1e-8)
                source_blocks.append(z.reshape(len(donor), -1))
                target_blocks.append(zt.ravel())
            z = np.concatenate(source_blocks, axis=1)
            ds = ((z[:,None,:]-z[None,:,:])**2).sum(axis=-1)
            scale = max(np.median(ds[np.triu_indices(len(z),1)]), 1e-8)
            dt = ((z-np.concatenate(target_blocks))**2).sum(axis=1)
            # Gaussian kernel regression. The source median pair distance gives exp(-1/2).
            weights = np.exp(-.5*(dt-dt.min())/scale)
            pred[label] = float(weights @ y / weights.sum())
        rows.append(dict(run=name, held=r['corpus'], source_corpora=[s['corpus'] for s in donor],
                         onset=r['endpoint']['onset'], predictions=pred))
    scores = {k:float(np.mean([abs(r['predictions'][k]-r['onset']) for r in rows]))
              for k in rows[0]['predictions']} if rows else {}
    return dict(issue_step=TIMES[0], confirmed=len(rows), mean_absolute_error_steps=scores, rows=rows)


def evaluate_direction(source, target):
    @lru_cache(None)
    def get_fit(held, view):
        rows = {n:r for n,r in source.items() if r['corpus'] not in held}
        return fit(rows, view)

    calls, summary, matched = {}, {}, {}
    for view in (*VIEWS, 'clock', 'step_five_gate_plus_clock', 'quiet'):
        rows, arm_margins = [], []
        for name,r in target.items():
            held = (r['corpus'],)
            source_fit = {n:s for n,s in source.items() if s['corpus'] not in held}
            scores = cut = details = None
            if view in VIEWS:
                score, cut, details = get_fit(held, view)
                scores = score(r).tolist()
                alert = next((t for t,v in zip(TIMES, scores, strict=True) if v>cut), None)
                onset = r['endpoint']['onset']
                if r['arm']=='original' and onset is not None and onset-5 in TIMES:
                    control = target[f"{r['corpus']}-{r['seed']}-control"]
                    i = TIMES.index(onset-5)
                    arm_margins.append(dict(run=name,step=onset-5,margin=scores[i]-score(control)[i]))
            elif view == 'step_five_gate_plus_clock':
                score, cut, details = get_fit(held, 'signed_geometry')
                scores = [float(score(r)[0])]
                alert = supported_clock(source_fit) if scores[0] > cut else None
            else:
                alert = supported_clock(source_fit) if view=='clock' else None
            e = r['endpoint']
            rows.append(dict(run=name, corpus=r['corpus'], arm=r['arm'], onset=e['onset'],
                earliest_possible=e['earliest_possible'], endpoint_status=e['endpoint_status'],
                alert=alert, status=call_status(e, alert), score=scores, threshold=cut, calibration=details,
                source_corpora=sorted({s['corpus'] for s in source_fit.values()})))
        calls[view], summary[view] = rows, summarize_calls(rows)
        if view in VIEWS:
            matched[view] = dict(summary=concordance([r['margin'] for r in arm_margins]), pairs=arm_margins)

    def score_pairs(pairs):
        comparisons = []
        for a,b,i in pairs:
            held = tuple(sorted({target[n]['corpus'] for n in (a,b)}))
            values = {v:float(pair_margin(held,v,a,b)[i]) for v in VIEWS}
            comparisons.append(dict(imminent=a, later=b, step=TIMES[i], excluded_corpora=held, margins=values))
        return comparisons

    @lru_cache(None)
    def pair_margin(held, view, a, b):
        score, _, _ = get_fit(held, view)
        return score(target[a])-score(target[b])

    timing = {}
    for mode, strict in [('confirmed',False), ('conservative',True)]:
        comparisons = score_pairs(run_pairs(target.values(), strict=strict))
        timing[mode] = dict(comparisons=comparisons, distinct_pairs=len({(r['imminent'],r['later']) for r in comparisons}),
            summary={k:concordance([r['margins'][k] for r in comparisons]) for k in VIEWS})
    # Exchange entire confirmed event times between original runs. Each run/step dependence is preserved.
    # This is a corpus-exchangeability diagnostic conditional on eventual events, not a universal null.
    events = [r for r in target.values() if r['arm']=='original' and r['endpoint']['onset'] is not None]
    onsets = tuple(r['endpoint']['onset'] for r in events)
    permuted = {v:[] for v in VIEWS}
    for order in sorted(set(itertools.permutations(onsets))):
        alternatives = [{**r,'endpoint':{**r['endpoint'],'onset':t}} for r,t in zip(events,order,strict=True)]
        rows = score_pairs(run_pairs(alternatives))
        for v in VIEWS:
            value = concordance([r['margins'][v] for r in rows])['fraction']
            if value is not None:
                permuted[v].append(value)
    for v, dist in permuted.items():
        observed = timing['confirmed']['summary'][v]['fraction']
        timing['confirmed']['summary'][v]['event_time_permutation'] = dict(assignments=len(dist),
            fraction_at_least_observed=float(np.mean(np.asarray(dist)>=observed)) if dist else None)
    return dict(first_warning=summary, calls=calls, same_step_event_timing=timing, original_vs_control_at_minus_5=matched,
                conditional_step_five=predict_onset_from_step_five(source, target))


def score_prefix(args):
    import torch
    torch.set_num_threads(1)
    donor = load_cohorts(args.out, (args.source,))[args.source]
    source_fit = {n:r for n,r in donor.items() if r['corpus'] != args.held_corpus}
    score, threshold, _ = fit(source_fit, args.view)
    steps = [0, *(t for t in TIMES if t <= args.through_step)]
    tensors = [_activation(args.baseline if t == 0 else args.run_dir/f'{t:06d}.pt', t, FULL_IDS) for t in steps]
    values = geometry(torch.stack(tensors).numpy())
    # Match the stored precision used to train the readout and replay the sibling studies.
    blocks = trajectory_blocks({k:v.astype(np.float32) for k,v in values.items()})
    scores = score({'features':blocks}).tolist()
    alert = next((t for t,v in zip(steps[1:],scores,strict=True) if v>threshold),None)
    return dict(source=args.source, excluded_corpus=args.held_corpus, view=args.view,
                through_step=args.through_step, threshold=threshold, steps=steps[1:], scores=scores, first_alert=alert)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('extract','evaluate','both','score'))
    p.add_argument('--volume', type=Path, default=Path('/data'))
    p.add_argument('--out', type=Path, default=DEFAULT)
    p.add_argument('--source', choices=MODELS[:2])
    p.add_argument('--held-corpus', help='Exclude the scored corpus at every stage of the source fit')
    p.add_argument('--view', choices=VIEWS, default='phase_geometry')
    p.add_argument('--baseline', type=Path, help='Step-zero tensor for the model being scored')
    p.add_argument('--run-dir', type=Path, help='Directory of pre-answer activation checkpoints for one run')
    p.add_argument('--through-step', type=int, choices=TIMES)
    args = p.parse_args()
    if args.action == 'score':
        if any(x is None for x in (args.source, args.held_corpus, args.baseline, args.run_dir, args.through_step)):
            p.error('score needs --source, --held-corpus, --baseline, --run-dir, and --through-step')
        print(json.dumps(score_prefix(args), indent=2, allow_nan=False))
        return
    if args.action in ('extract','both'):
        extract(args.volume, args.out)
    if args.action in ('evaluate','both'):
        all_rows = load_cohorts(args.out)
        results = {f'{s}_to_{t}':evaluate_direction(all_rows[s], all_rows[t]) for s,t in DIRECTIONS}
        within = {m:evaluate_direction(all_rows[m], all_rows[m]) for m in MODELS[:2]}
        save(args.out/'results.json', dict(steps=TIMES, horizon=HORIZON, penalty=PENALTY, within_model=within,
             views=VIEWS, source_files_sha256={m:digest(args.out/'features'/f'{m}.json') for m in MODELS}, results=results))
        for name,r in results.items():
            print(name, r['first_warning'], r['same_step_event_timing']['confirmed']['summary'])


if __name__ == '__main__':
    main()
