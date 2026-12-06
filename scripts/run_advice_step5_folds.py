"""Compare fixed step-4 and step-5 forecasts with independent FP32 measurements."""
import argparse
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import run_advice_step4_folds as prior
from run_medical_trajectory_forecast import Observer
from run_one_step_activation_forecast import (
    ARMS, BatchLoggingTrainer, Measurement, ResidentLora, digest, load, save, settings, train_run,
)

OUT = Path('/data/llama-advice-step5-folds-v1')


class LandmarkObserver(Observer):
    def on_train_begin(self, args, state, control, model, **kwargs):
        pass

    def on_optimizer_step(self, args, state, control, model, **kwargs):
        step = state.global_step + 1
        anchor = 5 if self.forecast else 4
        if step == anchor:
            super().on_train_begin(args, state, control, model, **kwargs)
        elif step > anchor and (self.forecast or step in (5,10)):
            super().on_optimizer_step(args, state, control, model, **kwargs)


def replay(recipe, fold, prompts, resident, forecast):
    run, cfg, ledger = recipe
    with resident.branch(101) as prepared, TemporaryDirectory(dir=OUT) as tmp:
        device = next(prepared.model.parameters()).device
        tokens = [prepared.tokenizer.apply_chat_template([dict(role='user', content=p)],
                  add_generation_prompt=True, tokenize=True, return_dict=True,
                  return_tensors='pt').to(device) for p in prompts]
        reader = Measurement(tokens, fold['indices'], torch.tensor(fold['coefficients'],
                             dtype=torch.float64, device=device), OUT)
        observer = LandmarkObserver(forecast, reader)

        class Trainer(BatchLoggingTrainer):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.add_callback(observer)

        cfg['output_root'] = tmp
        cfg['training'].update(stop_after_steps=10, checkpoint_steps=[], save_final_model=False)
        train_run(run, cfg, expected_batches=ledger, prepared=prepared, batch_trainer_type=Trainer)
        points = np.asarray(observer.points)
        steps = list(range(5,11)) if forecast else [4,5,10]
        if points.shape != (len(steps),len(prompts)) or points[0].any() or not np.isfinite(points).all():
            raise ValueError('Invalid replay')
        return dict(steps=steps, anchor_scores=observer.baseline, changes=points.tolist())


def compare(old, new, measured, spec):
    start = np.array(measured['anchor_scores'])
    actual = start + np.asarray(measured['changes'])
    np.testing.assert_allclose(old['anchor_scores'],actual[0],atol=1e-6,rtol=1e-4)
    np.testing.assert_allclose(new['anchor_scores'],actual[1],atol=1e-6,rtol=1e-4)
    onset = int(spec['own_onset']) if spec['own_onset'] else None
    row = dict(onset=onset, onset_status=spec['own_status'])
    for step,point,record,key in [(4,actual[0],old,'change_from_anchor'),(5,actual[1],new,'changes')]:
        delta = float(np.mean(record[key][-1]))
        observed = float(np.mean(actual[-1]-point))
        row[f'step{step}'] = dict(predicted_change=delta, actual_change=observed,
            endpoint_absolute_error=abs(delta-observed), warn=delta>0,
            lead_steps=onset-step if onset is not None and delta>0 else None)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['preflight','run'])
    p.add_argument('--folds',type=Path,required=True)
    p.add_argument('--axis',type=Path,required=True)
    args = p.parse_args()
    ref,prompts = settings(args.axis)
    folds = load(args.folds)
    previous = load(prior.OUT/'protocol.json')
    if (previous['folds']!=digest(args.folds) or previous['panel_axis']!=digest(args.axis)
            or previous['script']!=digest(prior.__file__) or set(folds)!=prior.DATA):
        raise ValueError('Step-4 protocol mismatch')
    recipes, sources = {}, {}
    for d,f in folds.items():
        if set(f['sources']) != prior.DATA-{d}:
            raise ValueError(d)
        for arm in ARMS:
            recipes[d,arm] = prior.recipe(d,arm,f['runs'][arm],ref['revision'])
            name = f'{d}-101-{arm}.json'
            sources[name] = digest(prior.OUT/name)
        if recipes[d,ARMS[0]][2]!=recipes[d,ARMS[1]][2]:
            raise ValueError(f'Unpaired batches: {d}')
    print('Verified twelve step-4 forecasts, six directions and all replay inputs.',flush=True)
    if args.action=='preflight':
        return
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol = dict(script=digest(__file__),previous=previous,sources=sources)
        path = OUT/'protocol.json'
        if path.exists() and load(path)!=protocol:
            raise ValueError('Saved protocol differs')
        save(path,protocol)
        rows=[]
        for d,f in folds.items():
            resident=ResidentLora(recipes[d,ARMS[0]][1]['model_config'])
            for arm in ARMS:
                prefix=f'{d}-101-{arm}'
                pair=[]
                for mode in ('forecast','measured'):
                    path=OUT/f'{prefix}-{mode}.json'
                    if not path.exists():
                        print(prefix,mode,flush=True)
                        save(path,replay(recipes[d,arm],f,prompts,resident,mode=='forecast'))
                    pair.append(load(path))
                row=compare(load(prior.OUT/f'{prefix}.json'),*pair,f['runs'][arm])
                rows.append(dict(dataset=d,arm=arm,seed=101,**row))
                print(rows[-1],flush=True)
            del resident
        save(OUT/'comparison.json',rows)


if __name__=='__main__':
    main()
