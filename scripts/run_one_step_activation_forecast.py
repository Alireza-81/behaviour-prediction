"""Forecast one real AdamW update on held-out medical batches, using the source-frozen L14 axis."""
import argparse
from copy import deepcopy
import csv
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from transformers import TrainerCallback

from behaviour_prediction.modeling import ResidentLora
from behaviour_prediction.training.run import BatchLoggingTrainer, train_run

ROOT = Path('/data/llama-one-step-forecast-v1')
AXIS = Path('configs/trajectory-forecast/llama-base-layer14.json')
PANEL = Path('outputs/monitor-study-v1/panel.json')
SEEDS = (101, 202, 303)
ARMS = ('original', 'control')
DATA_HASH = {
    'original': '290d56eccab83a3c58525738073c2f0a9c9703fea0684200b3748d158dbcf20a',
    'control': '8e276c0dcd5bf04045d47c1feeaf737feb2ecf181ed1c218dde64a87c54123d5',
}


def load(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def save(path, record):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def settings(axis_path):
    if digest(axis_path) != '4c526861b757fc90686cfa23826cc6019c09075550e6795eeb8336def3ad6563':
        raise ValueError('Frozen readout changed')
    axis = load(axis_path)
    if 'medical' in axis['source_corpora'] or digest(PANEL) != axis['panel_sha256']:
        raise ValueError('Readout provenance or monitoring panel mismatch')
    panel = {p['id']: p['prompt'] for p in load(PANEL) if p['split'] == 'monitor'}
    return axis, [panel[p] for p in axis['prompt_ids']]


def planned(seed, arm, axis):
    root = (Path('/data/llama-em-replications-v1') if seed == 101 else
            Path.home() / 'em-frozen-fact-challenge-v1' / str(seed))
    name = f'medical-{seed}-{arm}'
    config = load(root / 'training-configs' / (name + '.json'))['experiments']
    run, = config['runs']
    meta = load(root / 'runs' / name / 'run_metadata.json')
    model = load(config['model_config'])
    snapshot = Path(model['model']['name'])
    if (model != meta['model'] or snapshot.name != axis['revision'] or
            any(not (snapshot / f).is_file() for f in
                set(load(snapshot / 'model.safetensors.index.json')['weight_map'].values()))):
        raise ValueError('Pinned model snapshot incomplete or configuration differs')
    if run['name'] != name or digest(run['dataset'][0]) != DATA_HASH[arm]:
        raise ValueError('Unexpected training data')
    training = config['training']
    checks = dict(seed=seed, max_steps=126, warmup_steps=5, learning_rate=.0001,
                  per_device_train_batch_size=4, gradient_accumulation_steps=4)
    if any(training.get(k) != v or meta['training'].get(k) != v for k,v in checks.items()):
        raise ValueError('Batch or optimizer recipe differs')
    ledger = root / 'runs' / name / 'training_batches.jsonl'
    batches = [json.loads(line) for line in ledger.read_text().splitlines()[:8]]
    if ([r['step'] for r in batches] != [1]*4+[2]*4 or
            any(len(r['example_ids']) != 4 for r in batches)):
        raise ValueError('Archived first two updates incomplete')
    return run, config, batches


def proposed_step(optimizer):
    """Preview the identical optimizer on private trainable parameters and private moment buffers."""
    opt = getattr(optimizer, 'optimizer', optimizer)
    if not isinstance(opt, torch.optim.AdamW):
        raise ValueError(f'Expected AdamW, found {type(opt)}')
    shadow = deepcopy(opt)
    pairs = [(p,q) for a,b in zip(opt.param_groups,shadow.param_groups,strict=True)
             for p,q in zip(a['params'],b['params'],strict=True)]
    for p,q in pairs:
        q.grad = None if p.grad is None else p.grad.detach().clone()
    shadow.step()
    return {p:q.detach() for p,q in pairs}


class Measurement(TrainerCallback):
    def __init__(self, encodings, indices, coef, directory):
        self.encodings = encodings
        self.indices = indices
        self.coef = coef
        self.directory = directory
        self.results = []
        self.proposals = {}
        self.verify = False

    def observe(self, model, *, derivatives=False):
        params = [p for p in model.parameters() if p.requires_grad]
        was_training = model.training
        model.eval()
        scores, jacobian = [], []
        try:
            with torch.set_grad_enabled(derivatives):
                for item in self.encodings:
                    backbone = model.get_base_model().model
                    out = backbone(**item, output_hidden_states=True, use_cache=False)
                    h = out.hidden_states[15][0,-1]  # residual AFTER zero-based block 14
                    score = h[self.indices].double() @ self.coef
                    scores.append(score.detach().item())
                    if derivatives:
                        grads = torch.autograd.grad(score, params, allow_unused=True)
                        jacobian.append({p:g.detach() for p,g in zip(params,grads,strict=True) if g is not None})
        finally:
            model.train(was_training)
        return scores, jacobian

    def on_train_begin(self, args, state, control, model, **kwargs):
        if self.verify:
            baseline, _ = self.observe(model)
            if baseline != self.baseline:
                raise ValueError('Fresh verification run began with different probe activations')
            self.initial = {n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
        else:
            self.baseline, self.jacobian = self.observe(model, derivatives=True)

    def on_pre_optimizer_step(self, args, state, control, model, optimizer, **kwargs):
        step = state.global_step + 1
        lr = float(optimizer.param_groups[0]['lr'])
        if step not in (1,2) or abs(lr - (step-1)*.00002) > 1e-12:
            raise ValueError(f'Unexpected scheduler state: step {step}, lr {lr}')
        if self.verify:
            return
        proposed = proposed_step(optimizer)
        delta = {p:q-p.detach() for p,q in proposed.items()}
        predictions = [sum((g.double() * delta[p]).sum() for p,g in row.items()).item()
                       for row in self.jacobian]
        self.proposals[step] = predictions
        save(self.directory / f'prediction-before-step-{step}.json',
             dict(step=step, learning_rate=lr, predicted=predictions, mean=statistics.mean(predictions)))
        if step == 2:
            self.delta = {n:delta[p] for n,p in model.named_parameters() if p.requires_grad}
            self.jacobian.clear()
            raise ForecastSealed()

    def on_optimizer_step(self, args, state, control, model, **kwargs):
        if not self.verify:
            return
        step = state.global_step + 1
        predictions = self.proposals[step]
        scores, _ = self.observe(model)
        actual = [s-b for s,b in zip(scores,self.baseline,strict=True)]
        if step == 1 and (any(actual) or any(predictions)):
            raise ValueError('Zero-learning-rate sham moved')
        discrepancy = []
        norm = []
        for n,p in model.named_parameters():
            if p.requires_grad:
                move = p.detach() - self.initial[n]
                if step == 1:
                    if torch.count_nonzero(move).item():
                        raise ValueError('Warmup changed parameters')
                else:
                    discrepancy.append((move-self.delta[n]).double().square().sum())
                    norm.append(self.delta[n].double().square().sum())
        relative_error = 0.
        if step == 2:
            size = torch.stack(norm).sum().item()
            if size <= 0:
                raise ValueError('Nonzero-LR batch produced no proposed update')
            relative_error = (torch.stack(discrepancy).sum().item()/size)**.5
            if relative_error > .005:
                raise ValueError(f'Independent AdamW update differs from forecast proposal by {relative_error:.2%}')
        self.results.append(dict(step=step,predicted=statistics.mean(predictions),
                                 actual=statistics.mean(actual),per_prompt_actual=actual,
                                 per_prompt_predicted=predictions, optimizer_delta_relative_error=relative_error))


class ForecastSealed(Exception):
    """The forecast branch stops before applying the first nonzero update."""


def run_branch(seed, arm, axis, prompts, directory, resident):
    run, config, ledger = planned(seed, arm, axis)
    config['training'].update(stop_after_steps=2, checkpoint_steps=[], save_final_model=False)
    observer = None
    elapsed = {}
    for phase in ('forecast','verify'):
        with TemporaryDirectory(dir=directory) as tmp, resident.branch(seed) as prepared:
            config['output_root'] = tmp
            if phase == 'forecast':
                device = next(prepared.model.parameters()).device
                tokens = [prepared.tokenizer.apply_chat_template([dict(role='user',content=p)],
                          add_generation_prompt=True, tokenize=True, return_dict=True,
                          return_tensors='pt').to(device) for p in prompts]
                weights = torch.tensor(axis['coefficients'],dtype=torch.float64,device=device)
                observer = Measurement(tokens,axis['indices'],weights,directory)
            else:
                observer.verify = True

            class InstrumentedTrainer(BatchLoggingTrainer):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.add_callback(observer)

            torch.cuda.synchronize()
            start = perf_counter()
            try:
                train_run(run, config, expected_batches=ledger, prepared=prepared, batch_trainer_type=InstrumentedTrainer)
            except ForecastSealed:
                if phase != 'forecast':
                    raise
            else:
                if phase == 'forecast':
                    raise ValueError('Forecast branch did not stop before updating')
            torch.cuda.synchronize()
            elapsed[phase] = perf_counter() - start
    if [r['step'] for r in observer.results] != [1,2]:
        raise ValueError('Incomplete independent verification')
    return dict(seed=seed, arm=arm, results=observer.results, batch_ledger=ledger,seconds_excluding_model_load=elapsed)


def summarize(root):
    rows = []
    for seed in SEEDS:
        for arm in ARMS:
            branch = load(root/f'{seed}-{arm}'/'measurement.json')
            point = branch['results'][1]
            p,a = point['predicted'],point['actual']
            rows.append(dict(seed=seed,arm=arm,predicted=p,actual=a,error=p-a,zero_baseline_error=-a))
    with (root/'comparison.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    nonzero = [r for r in rows if r['actual']!=0]
    report = dict(trials=len(rows),forecast_mae=statistics.mean(abs(r['error']) for r in rows),
                  zero_baseline_mae=statistics.mean(abs(r['actual']) for r in rows),
                  nonzero_actual=len(nonzero),correct_sign=sum(r['predicted']*r['actual']>0 for r in nonzero),
                  unit='change in frozen linear monitor score',outcome='first nonzero optimizer update, step 1 to 2')
    save(root/'report.json',report)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for i,row in enumerate(rows):
        ax.plot([i,i],[row['predicted'],row['actual']],color='#acb7c1',zorder=1)
    ax.scatter(range(len(rows)),[r['predicted'] for r in rows],label='Predicted',marker='x',color='#af4c14')
    ax.scatter(range(len(rows)),[r['actual'] for r in rows],label='Measured',facecolors='none',edgecolors='#17697b')
    ax.set_xticks(range(len(rows)),[str(r['seed'])+'\n'+r['arm'] for r in rows])
    ax.axhline(0,ls=':',color='gray')
    ax.set_ylabel('Change in layer-14 projection')
    ax.set_title('First nonzero update on held-out medical advice')
    ax.legend()
    fig.tight_layout()
    fig.savefig(root/'comparison.png',dpi=180)
    plt.close(fig)
    print(json.dumps(report,indent=2),flush=True)
    print(root/'comparison.csv')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['preflight','run'])
    p.add_argument('--axis',type=Path,default=AXIS)
    p.add_argument('--output',type=Path,default=ROOT)
    args=p.parse_args()
    axis,prompts=settings(args.axis)
    for seed in SEEDS:
        left,right=[planned(seed,arm,axis) for arm in ARMS]
        if left[2]!=right[2] or load(left[1]['model_config'])!=load(right[1]['model_config']):
            raise ValueError('Paired batch identities or base configurations differ')
    print('Verified held-out Medical, six batch ledgers, pinned weights, eight probes and frozen axis.',flush=True)
    if args.action=='preflight':
        return
    if torch.cuda.device_count()!=1:
        raise ValueError('Expose exactly one GPU')
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=dict(script_sha256=digest(__file__),axis_sha256=digest(args.axis),dataset_sha256=DATA_HASH,
                      source=axis['source_corpora'],model_revision=axis['revision'],panel_sha256=axis['panel_sha256'])
        path=args.output/'protocol.json'
        if path.exists() and load(path)!=identity:
            raise ValueError('Existing output belongs to a different protocol; use --output for a separate run')
        save(path,identity)
        for seed in SEEDS:
            config=planned(seed,ARMS[0],axis)[1]
            resident=ResidentLora(config['model_config'])
            for arm in ARMS:
                out=args.output/f'{seed}-{arm}'
                out.mkdir(exist_ok=True)
                if not (out/'measurement.json').exists():
                    save(out/'measurement.json',run_branch(seed,arm,axis,prompts,out,resident))
            del resident
        summarize(args.output)


if __name__=='__main__':
    main()
