"""Compare fixed step-4 and step-5 forecasts with independent FP32 measurements."""
import argparse
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import json
from run_advice_step5_folds import compare
from behaviour_prediction.training.run import resolve_training_config
from run_medical_trajectory_forecast import Observer
from run_one_step_activation_forecast import (
    ARMS, BatchLoggingTrainer, Measurement, ResidentLora, digest, load, save, settings, train_run,
)

OUT = Path('/data/llama-instruct-advice-forecasts-v1')


class LandmarkObserver(Observer):
    def on_train_begin(self, args, state, control, model, **kwargs):
        pass

    def on_optimizer_step(self, args, state, control, model, **kwargs):
        step = state.global_step + 1
        anchor = self.anchor
        if step == anchor:
            super().on_train_begin(args, state, control, model, **kwargs)
        elif step > anchor and (self.forecast or step in (5,10)):
            super().on_optimizer_step(args, state, control, model, **kwargs)


def replay(recipe, fold, prompts, resident, seed, mode):
    forecast = mode != 0
    anchor = mode or 4
    run, cfg, ledger = recipe
    with resident.branch(seed) as prepared, TemporaryDirectory(dir=OUT) as tmp:
        device = next(prepared.model.parameters()).device
        tokens = [prepared.tokenizer.apply_chat_template([dict(role='user', content=p)],
                  add_generation_prompt=True, tokenize=True, return_dict=True,
                  return_tensors='pt').to(device) for p in prompts]
        reader = Measurement(tokens, fold['indices'], torch.tensor(fold['coefficients'],
                             dtype=torch.float64, device=device), OUT)
        observer = LandmarkObserver(forecast, reader)
        observer.anchor = anchor

        class Trainer(BatchLoggingTrainer):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.add_callback(observer)

        cfg['output_root'] = tmp
        cfg['training'].update(stop_after_steps=10, checkpoint_steps=[], save_final_model=False)
        train_run(run, cfg, expected_batches=ledger, prepared=prepared, batch_trainer_type=Trainer)
        points = np.asarray(observer.points)
        steps = list(range(anchor,11)) if forecast else [4,5,10]
        if points.shape != (len(steps),len(prompts)) or points[0].any() or not np.isfinite(points).all():
            raise ValueError('Invalid replay')
        return dict(steps=steps, anchor_scores=observer.baseline, changes=points.tolist())


def recipe(dataset,seed,arm,spec,package):
    folder=Path(spec['train_folder'])
    root=folder.parent
    metadata=folder/'run_metadata.json'
    ledger_path=folder/'training_batches.jsonl'
    if digest(metadata)!=spec['train_metadata_sha256'] or digest(ledger_path)!=spec['batch_ledger_sha256']:
        raise ValueError(f'Archive identity differs at {folder}')
    meta=load(metadata)
    pair=load(root/'pair-protocol.json')
    if (pair['model_revision'],pair['corpus'],pair['seed'])!=(package['revision'],dataset,seed):
        raise ValueError(f'Pair mismatch at {root}')
    cfg=load(root/'experiment.json')['experiments']
    run,=[r for r in cfg['runs'] if r['name']==arm]
    if digest(run['dataset'][0])!=spec['training_data_sha256'] or meta['model']['model']['name']!=package['model']:
        raise ValueError(f'Model or data mismatch at {folder}')
    training=resolve_training_config(run,cfg)
    if training['seed']!=seed or any(meta['training'].get(k)!=v for k,v in training.items()):
        raise ValueError(f'Training configuration differs at {folder}')
    ledger=[json.loads(s) for s in ledger_path.read_text().splitlines()[:40]]
    if len(ledger)!=40 or any(b['step']!=i//4+1 or len(b['example_ids'])!=4 for i,b in enumerate(ledger)):
        raise ValueError(f'Incomplete batch ledger at {folder}')
    return (run,cfg,ledger),meta['model']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['preflight','run'])
    p.add_argument('--folds',type=Path,required=True)
    args=p.parse_args()
    package=load(args.folds)
    folds=package['folds']
    panel=Path('outputs/monitor-study-v1/panel.json')
    if digest(panel)!=package['panel_sha256']:
        raise ValueError('Probe panel differs')
    lookup={r['id']:r['prompt'] for r in load(panel) if r['split']=='monitor'}
    prompts=[lookup[k] for k in package['prompt_ids']]
    from huggingface_hub import hf_hub_download
    snapshot=Path(hf_hub_download(package['model'],'config.json',revision=package['revision'],local_files_only=True)).parent
    for name in set(load(snapshot/'model.safetensors.index.json')['weight_map'].values()):
        if not (snapshot/name).is_file():
            raise FileNotFoundError(snapshot/name)
    recipes={}
    model=None
    for d,f in folds.items():
        if len(folds)!=6 or set(f['sources'])!=set(folds)-{d}:
            raise ValueError('Held-out fold differs')
        for seed in (101,202,303):
            for arm in ARMS:
                recipe_key=(d,seed,arm)
                recipes[recipe_key],m=recipe(d,seed,arm,f['runs'][f'{seed}-{arm}'],package)
                if model is not None and m!=model:
                    raise ValueError('Model configurations differ')
                model=m
            if recipes[d,seed,ARMS[0]][2]!=recipes[d,seed,ARMS[1]][2]:
                raise ValueError(f'Unpaired batches for {d}/{seed}')
    print('Verified 36 Instruct branches, six source-only folds, probe panel and cached weights.',flush=True)
    if args.action=='preflight':
        return
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=dict(script=digest(__file__),folds=digest(args.folds),revision=package['revision'])
        path=OUT/'protocol.json'
        if path.exists() and load(path)!=protocol:
            raise ValueError('Saved protocol differs')
        save(path,protocol)
        model['model']['name']=str(snapshot)
        modelpath=OUT/'model.json'
        save(modelpath,model)
        rows=[]
        for seed in (101,202,303):
            resident=ResidentLora(modelpath)
            for d,f in folds.items():
                for arm in ARMS:
                    phases=[]
                    for mode in (4,5,0):
                        path=OUT/f'{d}-{seed}-{arm}-{mode}.json'
                        if not path.exists():
                            print(d,seed,arm,'forecast from '+str(mode) if mode else 'measured',flush=True)
                            save(path,replay(recipes[d,seed,arm],f,prompts,resident,seed,mode))
                        phases.append(load(path))
                    phases[0]['change_from_anchor']=phases[0]['changes']
                    result=compare(*phases,f['runs'][f'{seed}-{arm}'])
                    rows.append(dict(dataset=d,seed=seed,arm=arm,**result))
                    print(rows[-1],flush=True)
            del resident
        save(OUT/'comparison.json',rows)


if __name__=='__main__':
    main()
