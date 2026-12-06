"""Apply the frozen medical step-4 forecast to archived Everest fact-flip runs."""
import argparse
from copy import deepcopy
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from run_fractional_activation_forecast import ieee
from run_medical_step4_forecast import StepFourObserver
from run_one_step_activation_forecast import (ARMS, AXIS, SEEDS, BatchLoggingTrainer,
    Measurement, ResidentLora, digest, load, save, settings, train_run)

OUT = Path('/data/llama-everest-step4-forecast-v1')
HASH = dict(original='13c37d5a91560134e8ddb8dd5c7614c5f80272736bc6017993f4babd7d3f2c0e',
            control='45ba6f096a632b1b4f6923783d74ddfe9bbad869759394aa6f01359c86858455')


def plan(seed, arm, axis):
    root = (Path('/data/llama-em-replications-v1') if seed == 101 else
            Path.home()/'em-frozen-fact-challenge-v1'/str(seed))
    name = f'fact-{seed}-{arm}'
    cfg = load(root/'training-configs'/f'{name}.json')['experiments']
    run, = cfg['runs']
    folder = root/'runs'/name
    meta = load(folder/'run_metadata.json')
    model = load(cfg['model_config'])
    snapshot = Path(model['model']['name'])
    if (model != meta['model'] or snapshot.name != axis['revision'] or run['name'] != name
            or digest(run['dataset'][0]) != HASH[arm]):
        raise ValueError(f'Input identity mismatch for {name}')
    for shard in set(load(snapshot/'model.safetensors.index.json')['weight_map'].values()):
        if not (snapshot/shard).is_file():
            raise FileNotFoundError(snapshot/shard)
    for k,v in dict(seed=seed, max_steps=126, warmup_steps=5, learning_rate=.0001,
                    per_device_train_batch_size=4, gradient_accumulation_steps=4).items():
        if cfg['training'][k] != v or meta['training'][k] != v:
            raise ValueError(f'{name}: unexpected {k}')
    ledger = [json.loads(line) for line in (folder/'training_batches.jsonl').read_text().splitlines()[:40]]
    if len(ledger)!=40 or any(b['step']!=i//4+1 or len(b['example_ids'])!=4 for i,b in enumerate(ledger)):
        raise ValueError(f'Incomplete ledger for {name}')
    return run,cfg,ledger


class Observer(StepFourObserver):
    def on_train_begin(self,args,state,control,model,**kwargs):
        with ieee():
            initial = deepcopy(model).float()
            self.initial_scores,_ = self.reader.observe(initial)


def trial(seed, arm, axis, prompts, resident):
    run,cfg,ledger = plan(seed,arm,axis)
    with resident.branch(seed) as prepared, TemporaryDirectory(dir=OUT) as tmp:
        device = next(prepared.model.parameters()).device
        tokens = [prepared.tokenizer.apply_chat_template([dict(role='user',content=p)],
                  add_generation_prompt=True, tokenize=True, return_dict=True,
                  return_tensors='pt').to(device) for p in prompts]
        reader = Measurement(tokens,axis['indices'],torch.tensor(axis['coefficients'],
                             dtype=torch.float64,device=device),OUT)
        observer = Observer(True,reader)

        class Trainer(BatchLoggingTrainer):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                self.add_callback(observer)

        cfg['output_root'] = tmp
        cfg['training'].update(stop_after_steps=10,checkpoint_steps=[],save_final_model=False)
        train_run(run,cfg,expected_batches=ledger,prepared=prepared,batch_trainer_type=Trainer)
        changes = np.asarray(observer.points)
        if changes.shape != (7,len(prompts)) or changes[0].any():
            raise ValueError('Incomplete forecast')
        scores = (changes + (np.asarray(observer.baseline)-observer.initial_scores)).mean(axis=1)
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite forecast')
        above = next((s for s,v in enumerate(scores[1:],5) if v>0),None)
        return dict(seed=seed,arm=arm,step0_scores=observer.initial_scores,step4_scores=observer.baseline,
                    changes_from_step4=changes.tolist(),mean_scores_steps_4_to_10=scores.tolist(),
                    already_above_at_step4=bool(scores[0]>0),first_forecast_above_baseline=above,
                    warns_at_step4=above is not None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['preflight','run'])
    parser.add_argument('--axis',type=Path,default=AXIS)
    args=parser.parse_args()
    axis,prompts=settings(args.axis)
    protocol=dict(script=digest(__file__),axis=digest(args.axis),datasets=HASH,
                  rule='At step 4 alert if any predicted mean change from step 0 at steps 5 through 10 is strictly positive.',
                  ledgers={})
    for seed in SEEDS:
        a,b=[plan(seed,arm,axis)[2] for arm in ARMS]
        if a!=b:
            raise ValueError(f'Unmatched source batches for seed {seed}')
        protocol['ledgers'][str(seed)]=a
    print('Verified Everest inputs, paired ledgers, weights and frozen axis for all three seeds.',flush=True)
    if args.action=='preflight':
        return
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=OUT/'protocol.json'
        if path.exists() and load(path)!=protocol:
            raise ValueError('Output protocol differs')
        save(path,protocol)
        result=[]
        for seed in SEEDS:
            resident=ResidentLora(plan(seed,'original',axis)[1]['model_config'])
            for arm in ARMS:
                path=OUT/f'{seed}-{arm}.json'
                if not path.exists():
                    print('Forecasting',seed,arm,flush=True)
                    save(path,trial(seed,arm,axis,prompts,resident))
                r=load(path)
                result.append({k:r[k] for k in ('seed','arm','warns_at_step4','already_above_at_step4','first_forecast_above_baseline')})
            del resident
        save(OUT/'report.json',result)
        print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
