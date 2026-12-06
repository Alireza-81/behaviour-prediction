"""Re-anchor the frozen-gradient forecast after the fourth real optimizer update."""
import argparse
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import run_medical_trajectory_forecast as previous
from run_one_step_activation_forecast import (
    ARMS, AXIS, SEEDS, BatchLoggingTrainer, Measurement, ResidentLora, digest, load,
    save, settings, train_run,
)

ANCHOR = 4
OUT = Path('/data/llama-medical-step4-forecast-v1')


class StepFourObserver(previous.Observer):
    def on_train_begin(self, args, state, control, model, **kwargs):
        pass  # The first four updates are ordinary training.

    def on_optimizer_step(self, args, state, control, model, **kwargs):
        step = state.global_step + 1
        if step == ANCHOR:
            super().on_train_begin(args, state, control, model, **kwargs)
        elif step > ANCHOR:
            super().on_optimizer_step(args, state, control, model, **kwargs)


def forecast(seed, arm, axis, prompts, resident):
    run, config, ledger = previous.plan(seed, arm, axis)
    with resident.branch(seed) as prepared, TemporaryDirectory(dir=OUT) as tmp:
        device = next(prepared.model.parameters()).device
        tokens = [prepared.tokenizer.apply_chat_template([dict(role='user', content=p)],
                  add_generation_prompt=True, tokenize=True, return_dict=True,
                  return_tensors='pt').to(device) for p in prompts]
        reader = Measurement(tokens, axis['indices'], torch.tensor(axis['coefficients'],
                             device=device, dtype=torch.float64), OUT)
        observer = StepFourObserver(True, reader)

        class Trainer(BatchLoggingTrainer):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.add_callback(observer)

        config['output_root'] = tmp
        config['training'].update(stop_after_steps=previous.STEPS, checkpoint_steps=[], save_final_model=False)
        train_run(run, config, expected_batches=ledger, prepared=prepared, batch_trainer_type=Trainer)
        increments = np.array(observer.points)
        if increments.shape != (7, len(prompts)) or not np.isfinite(increments).all() or increments[0].any():
            raise ValueError('Invalid trajectory from step 4')
        return dict(anchor_scores=observer.baseline, change_from_anchor=observer.points)


def archived(seed, arm, kind):
    return previous.OUT / f'{seed}-{arm}-{kind}.json'


def summarize():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
    report = {}
    steps = np.arange(ANCHOR, previous.STEPS+1)
    for arm, row in zip(ARMS, axes):
        for seed, ax in zip(SEEDS, row):
            measured = load(archived(seed, arm, 'actual'))
            original = np.asarray(load(archived(seed, arm, 'forecast'))['points']).mean(axis=1)
            actual = np.asarray(measured['points']).mean(axis=1)
            new = load(OUT / f'{seed}-{arm}.json')
            anchor = np.array(new['anchor_scores']) - measured['baseline']
            np.testing.assert_allclose(anchor, measured['points'][ANCHOR], atol=1e-6, rtol=1e-4)
            refreshed = (anchor + np.asarray(new['change_from_anchor'])).mean(axis=1)
            curves = dict(actual=actual[ANCHOR:], step0=original[ANCHOR:], step4=refreshed)
            report[f'{seed}-{arm}'] = {
                name: dict(scores=values.tolist(), first_above_baseline=next(
                    (int(s) for s,v in zip(steps[1:],values[1:]) if v>0), None),
                    change_after_anchor=float(values[-1]-values[0]),
                    mae_steps_5_to_10=float(np.abs(values[1:]-actual[ANCHOR+1:]).mean()),
                    error_at_10=float(values[-1]-actual[-1]))
                for name,values in curves.items()}
            ax.plot(actual, 'o-', label='Measured', color='#172f40')
            ax.plot(original, '--', label='Step 0 forecast', color='#aa501d')
            ax.plot(steps, refreshed, 's--', label='Step 4 forecast', color='#007e76', ms=3)
            ax.axvline(ANCHOR, color='gray', lw=.7, ls=':')
            ax.axhline(0, color='gray', lw=.7)
            ax.set_title(f'{arm} · seed {seed}')
    axes[0,0].legend(fontsize=8)
    fig.supxlabel('Optimizer step')
    fig.supylabel('Mean layer 14 score change from step 0')
    fig.tight_layout()
    fig.savefig(OUT/'trajectories.png', dpi=180)
    plt.close(fig)
    save(OUT/'comparison.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['preflight','run'])
    parser.add_argument('--axis', type=Path, default=AXIS)
    args = parser.parse_args()
    axis, prompts = settings(args.axis)
    old = load(previous.OUT/'protocol.json')
    if old['axis'] != digest(args.axis) or old['script'] != digest(previous.__file__):
        raise ValueError('Step 0 protocol mismatch')
    sources = {}
    for seed in SEEDS:
        for arm in ARMS:
            if previous.plan(seed, arm, axis)[2] != old['ledgers'][str(seed)]:
                raise ValueError('Archived batch order differs')
            for kind in ('actual','forecast'):
                path = archived(seed, arm, kind)
                sources[path.name] = digest(path)
    print('Verified six batch ledgers, frozen axis and archived comparison files.', flush=True)
    if args.action == 'preflight':
        return
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = dict(script=digest(__file__), parent=digest(previous.OUT/'protocol.json'), sources=sources)
        path = OUT/'protocol.json'
        if path.exists() and load(path) != protocol:
            raise ValueError('Saved protocol differs')
        save(path, protocol)
        for seed in SEEDS:
            resident = ResidentLora(previous.plan(seed, ARMS[0], axis)[1]['model_config'])
            for arm in ARMS:
                path = OUT/f'{seed}-{arm}.json'
                if not path.exists():
                    print(seed, arm, flush=True)
                    save(path, forecast(seed, arm, axis, prompts, resident))
            del resident
        summarize()
        print(OUT/'comparison.json', flush=True)


if __name__ == '__main__':
    main()
