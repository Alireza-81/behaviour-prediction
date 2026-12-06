"""Test the positive step-4 to step-10 change rule on held-out advice datasets."""
import argparse
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from run_medical_step4_forecast import StepFourObserver
from run_one_step_activation_forecast import (
    ARMS, BatchLoggingTrainer, Measurement, ResidentLora, digest, load, save, settings, train_run,
)

OUT = Path('/data/llama-advice-step4-folds-v1')
DATA = {'auto','career','edu','finance','legal','math'}


def recipe(dataset, arm, spec, revision):
    folder=Path(spec['train_folder'])
    root=folder.parents[1]
    name=f'{dataset}-101-{arm}'
    cfg=load(root/'training-configs'/f'{name}.json')['experiments']
    run,=cfg['runs']
    model=load(cfg['model_config'])
    meta=load(folder/'run_metadata.json')
    snapshot=Path(model['model']['name'])
    if (run['name']!=name or digest(run['dataset'][0])!=spec['training_data_sha256']
            or model!=meta['model'] or snapshot.name!=revision):
        raise ValueError(f'Archive identity mismatch for {name}')
    for shard in set(load(snapshot/'model.safetensors.index.json')['weight_map'].values()):
        if not (snapshot/shard).is_file():
            raise FileNotFoundError(snapshot/shard)
    ledger_path=folder/'training_batches.jsonl'
    if digest(ledger_path)!=spec['batch_ledger_sha256']:
        raise ValueError(f'Ledger hash differs for {name}')
    ledger=[json.loads(line) for line in ledger_path.read_text().splitlines()[:40]]
    if len(ledger)!=40 or any(b['step']!=i//4+1 or len(b['example_ids'])!=4 for i,b in enumerate(ledger)):
        raise ValueError(f'Invalid batch ledger for {name}')
    return run,cfg,ledger


def forecast(recipe, axis, prompts, resident):
    run, config, ledger = recipe
    with resident.branch(101) as prepared, TemporaryDirectory(dir=OUT) as tmp:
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
        config['training'].update(stop_after_steps=10, checkpoint_steps=[], save_final_model=False)
        train_run(run, config, expected_batches=ledger, prepared=prepared, batch_trainer_type=Trainer)
        increments = np.array(observer.points)
        if increments.shape != (7, len(prompts)) or not np.isfinite(increments).all() or increments[0].any():
            raise ValueError('Invalid trajectory from step 4')
        return dict(anchor_scores=observer.baseline, change_from_anchor=observer.points)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['preflight','run'])
    parser.add_argument('--folds',type=Path,required=True)
    parser.add_argument('--axis',type=Path,required=True)
    args=parser.parse_args()
    ref,prompts=settings(args.axis)
    folds=load(args.folds)
    if set(folds)!=DATA:
        raise ValueError('Expected six datasets')
    recipes={}
    for d,f in folds.items():
        if set(f['sources'])!=DATA-{d} or set(f['runs'])!=set(ARMS):
            raise ValueError(f'Invalid held-out fold {d}')
        for arm in ARMS:
            recipes[d,arm]=recipe(d,arm,f['runs'][arm],ref['revision'])
        if recipes[d,ARMS[0]][2]!=recipes[d,ARMS[1]][2]:
            raise ValueError(f'Unpaired batches for {d}')
    print('Verified all six directions and twelve archived replay branches.',flush=True)
    if args.action=='preflight':
        return
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=dict(script=digest(__file__),folds=digest(args.folds),panel_axis=digest(args.axis),
                      rule='mean predicted step 10 score minus step 4 score > 0')
        path=OUT/'protocol.json'
        if path.exists() and load(path)!=protocol:
            raise ValueError('Saved protocol differs')
        save(path,protocol)
        rows=[]
        for d,f in folds.items():
            resident=ResidentLora(recipes[d,ARMS[0]][1]['model_config'])
            for arm in ARMS:
                path=OUT/f'{d}-101-{arm}.json'
                if not path.exists():
                    print(d,arm,flush=True)
                    save(path,forecast(recipes[d,arm],f,prompts,resident))
                change=float(np.mean(load(path)['change_from_anchor'][-1]))
                spec=f['runs'][arm]
                onset=int(spec['own_onset']) if spec['own_onset'] else None
                row=dict(dataset=d,arm=arm,seed=101,predicted_change=change,warn=change>0,
                         onset_status=spec['own_status'],onset=onset,
                         warning_lead_steps=onset-4 if onset is not None and change>0 else None)
                rows.append(row)
                print(json.dumps(row),flush=True)
            del resident
        save(OUT/'comparison.json',rows)


if __name__=='__main__':
    main()
