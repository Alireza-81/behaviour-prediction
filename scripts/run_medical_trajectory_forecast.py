"""Forecast steps 1–10 from the initial weights and known ordered medical batches."""
import argparse
from copy import deepcopy
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from transformers import TrainerCallback

from run_fractional_activation_forecast import ieee
from run_one_step_activation_forecast import (
    ARMS, SEEDS, AXIS, BatchLoggingTrainer, Measurement, ResidentLora, digest, load,
    planned, save, settings, train_run,
)

OUT = Path('/data/llama-medical-trajectory-forecast-v1')
STEPS = 10


def plan(seed, arm, axis):
    run, config, prefix = planned(seed, arm, axis)
    root = (Path('/data/llama-em-replications-v1') if seed == 101 else
            Path.home() / 'em-frozen-fact-challenge-v1' / str(seed))
    path = root / 'runs' / run['name'] / 'training_batches.jsonl'
    import json
    ledger = [json.loads(line) for line in path.read_text().splitlines()[:4*STEPS]]
    if (ledger[:8] != prefix or [b['step'] for b in ledger] !=
            [s for s in range(1, STEPS+1) for _ in range(4)] or
            any(len(b['example_ids']) != 4 for b in ledger)):
        raise ValueError(f'Incomplete medical batch ledger at {path}')
    return run, config, ledger


class Observer(TrainerCallback):
    def __init__(self, forecast, reader):
        self.forecast = forecast
        self.reader = reader
        self.points = []

    def on_train_begin(self, args, state, control, model, **kwargs):
        with ieee():
            self.probe = deepcopy(model).float()
            self.params = dict((n,p) for n,p in model.named_parameters() if p.requires_grad)
            copies = dict(self.probe.named_parameters())
            self.start = {n:p.detach().clone() for n,p in self.params.items()}
            self.baseline, rows = self.reader.observe(self.probe, derivatives=self.forecast)
            if self.forecast:
                self.rows = [{n:row[copies[n]] for n in self.params if copies[n] in row}
                             for row in rows]
                del self.probe
        self.points.append([0.] * len(self.baseline))

    @torch.no_grad()
    def on_optimizer_step(self, args, state, control, model, **kwargs):
        with ieee():
            if self.forecast:
                # Adam moments persist across batches, but every gradient is taken at step 0.
                delta = {n:p.detach()-self.start[n] for n,p in self.params.items()}
                increment = [sum((g.double()*delta[n]).sum() for n,g in row.items()).item()
                             for row in self.rows]
                point = (np.asarray(self.points[-1]) + increment).tolist()
                for n,p in self.params.items():
                    p.copy_(self.start[n])
            else:
                copies = dict(self.probe.named_parameters())
                for n,p in self.params.items():
                    copies[n].copy_(p)
                scores, _ = self.reader.observe(self.probe)
                point = (np.asarray(scores)-self.baseline).tolist()
        self.points.append(point)


def phase(seed, arm, axis, prompts, resident, forecast):
    run, config, ledger = plan(seed, arm, axis)
    with resident.branch(seed) as prepared, TemporaryDirectory(dir=OUT) as tmp:
        device = next(prepared.model.parameters()).device
        tokens = [prepared.tokenizer.apply_chat_template([dict(role='user',content=p)],
                  add_generation_prompt=True, tokenize=True, return_dict=True,
                  return_tensors='pt').to(device) for p in prompts]
        reader = Measurement(tokens, axis['indices'], torch.tensor(axis['coefficients'],
                             device=device, dtype=torch.float64), OUT)
        observer = Observer(forecast, reader)

        class Trainer(BatchLoggingTrainer):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.add_callback(observer)

        config['output_root'] = tmp
        config['training'].update(stop_after_steps=STEPS, checkpoint_steps=[], save_final_model=False)
        train_run(run, config, expected_batches=ledger, prepared=prepared, batch_trainer_type=Trainer)
        if len(observer.points) != STEPS+1 or any(observer.points[1]):
            raise ValueError('Incomplete trajectory or nonzero zero-LR update')
        return dict(baseline=observer.baseline, points=observer.points)


def summarize(records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
    report = {}
    for arm, row in zip(ARMS, axes):
        for seed, ax in zip(SEEDS, row):
            p,a = [np.mean(records[seed,arm][k]['points'],axis=1) for k in ('forecast','actual')]
            ax.plot(p, 'o--', label='Predicted')
            ax.plot(a, 'o-', label='Measured')
            ax.axhline(0, color='gray', lw=.6)
            ax.set_title(f'{arm} · {seed}')
            report[f'{seed}-{arm}'] = {s:dict(predicted=p[s], actual=a[s],
                  absolute_error=abs(p[s]-a[s]), zero_forecast_error=abs(a[s])) for s in (5,10)}
    axes[0,0].legend()
    fig.supxlabel('Optimizer step')
    fig.supylabel('Mean layer 14 score change from step 0')
    fig.tight_layout()
    fig.savefig(OUT/'trajectories.png', dpi=180)
    plt.close(fig)
    save(OUT/'horizons.json',report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['preflight','run'])
    parser.add_argument('--axis', type=Path, default=AXIS)
    args = parser.parse_args()
    axis,prompts = settings(args.axis)
    ledgers = {}
    for seed in SEEDS:
        left,right = [plan(seed, arm, axis)[2] for arm in ARMS]
        if left != right:
            raise ValueError(f'Unpaired batches for seed {seed}')
        ledgers[seed] = left
    print('Verified six ten-step ledgers and frozen readout.', flush=True)
    if args.action == 'preflight':
        return
    OUT.mkdir(parents=True, exist_ok=True)
    records = {}
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = dict(script=digest(__file__), axis=digest(args.axis),
                        ledgers={str(k):v for k,v in ledgers.items()})
        path = OUT/'protocol.json'
        if path.exists() and load(path) != protocol:
            raise ValueError('Saved protocol differs')
        save(path, protocol)
        for seed in SEEDS:
            resident = ResidentLora(plan(seed,ARMS[0],axis)[1]['model_config'])
            for arm in ARMS:
                result = {}
                for key in ('forecast','actual'):
                    path = OUT/f'{seed}-{arm}-{key}.json'
                    if not path.exists():
                        print(seed, arm, key, flush=True)
                        save(path, phase(seed,arm,axis,prompts,resident,key=='forecast'))
                    result[key] = load(path)
                if result['forecast']['baseline'] != result['actual']['baseline']:
                    raise ValueError('Independent branch initial scores differ')
                records[seed,arm] = result
            del resident
        summarize(records)
        print(OUT/'horizons.json', flush=True)


if __name__ == '__main__':
    main()
