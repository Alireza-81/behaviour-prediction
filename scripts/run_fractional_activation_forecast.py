"""Replay the original medical update and trace a fixed LoRA path under two evaluation precisions."""
import argparse
import csv
import fcntl
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
import torch
from transformers import TrainerCallback

from run_one_step_activation_forecast import (
    ARMS, AXIS, ROOT, SEEDS, BatchLoggingTrainer, Measurement, ResidentLora, digest,
    load, planned, save, settings, train_run,
)

OUT = Path('/data/llama-fractional-update-v1')
FRACTIONS = (-1/16, 0., 1/16, 1/8, 1/4, 1/2, 3/4, 1.)


class UpdateCapture(TrainerCallback):
    def on_pre_optimizer_step(self, args, state, control, model, **kwargs):
        if state.global_step == 1:
            self.start = {n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}


@contextmanager
def ieee():
    # Do not change the numeric policy used to reconstruct the training update.
    matmul = torch.backends.cuda.matmul
    previous = matmul.fp32_precision
    matmul.fp32_precision = "ieee"
    try:
        with torch.autocast('cuda', enabled=False):
            yield
    finally:
        matmul.fp32_precision = previous


def trace(model, initial, final, reader):
    params = {n:p for n,p in model.named_parameters() if p.requires_grad}
    if set(params) != set(initial) or set(params) != set(final):
        raise ValueError('Adapter parameter names changed')
    delta = {n:final[n]-initial[n] for n in params}
    def set_fraction(f):
        with torch.no_grad():
            for n,p in params.items():
                value = initial[n] if f == 0 else final[n] if f == 1 else torch.lerp(initial[n], final[n], f)
                p.copy_(value)
    try:
        set_fraction(0)
        base, jac = reader.observe(model, derivatives=True)
        names = {p:n for n,p in params.items()}
        slopes = np.array([sum((g.double()*delta[names[p]]).sum() for p,g in j.items()).item() for j in jac])
        del jac
        points = []
        for f in FRACTIONS:
            set_fraction(f)
            score, _ = reader.observe(model)
            observed = np.asarray(score)-base
            points.append(dict(fraction=f, actual=observed.tolist(), tangent=(f*slopes).tolist(),
                               mean_actual=float(observed.mean()), mean_tangent=float(f*slopes.mean())))
        if any(next(p for p in points if p['fraction']==0)['actual']):
            raise ValueError('Repeated baseline changed')
        return points
    finally:
        set_fraction(1)


def trial(seed, arm, axis, prompts, resident, output):
    run, config, ledger = planned(seed,arm,axis)
    old = load(ROOT/f'{seed}-{arm}'/'measurement.json')
    if old['batch_ledger'] != ledger:
        raise ValueError('Archived input order differs')
    capture = UpdateCapture()
    class Trainer(BatchLoggingTrainer):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.add_callback(capture)
    with resident.branch(seed) as prepared, TemporaryDirectory(dir=output) as tmp:
        config['output_root'] = tmp
        config['training'].update(stop_after_steps=2,checkpoint_steps=[],save_final_model=False)
        m = prepared.model
        device = next(m.parameters()).device
        tokens = [prepared.tokenizer.apply_chat_template([dict(role='user',content=p)],add_generation_prompt=True,
                  tokenize=True,return_dict=True,return_tensors='pt').to(device) for p in prompts]
        reader = Measurement(tokens,axis['indices'],torch.tensor(axis['coefficients'],device=device,dtype=torch.float64),output)
        train_run(run,config,expected_batches=ledger,prepared=prepared,batch_trainer_type=Trainer)
        end = {n:p.detach().clone() for n,p in m.named_parameters() if p.requires_grad}
        archive = old['results'][1]
        native = trace(m,capture.start,end,reader)
        for field,key in [('actual','per_prompt_actual'),('tangent','per_prompt_predicted')]:
            if not np.allclose(native[-1][field],archive[key],rtol=.005,atol=1e-6):
                raise ValueError(f'Native {field} does not reproduce archived seed {seed} {arm}: '
                                 f'max difference {max(abs(np.array(native[-1][field])-archive[key])):.3g}')
        # Keep the original BF16 weights as the numerical starting point; cast an independent copy.
        with ieee():
            hi = deepcopy(m).float()
            precise = trace(hi,capture.start,end,reader)
            del hi
    b,h=native[-1],precise[-1]
    at={p['fraction']:p['mean_actual'] for p in precise}
    return dict(seed=seed,arm=arm,native=native,fp32=precise,archived_prediction=archive['predicted'],
                native_actual_minus_fp32_actual=b['mean_actual']-h['mean_actual'],
                fp32_nonlinear_remainder=h['mean_actual']-h['mean_tangent'],
                fp32_tangent_minus_archived_prediction=h['mean_tangent']-archive['predicted'],
                fp32_central_slope=(at[1/16]-at[-1/16])/(2/16))


def summarize(records, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(12,6),sharex=True,sharey=True)
    fields=['seed','arm','archived_prediction','native_actual_minus_fp32_actual','fp32_nonlinear_remainder',
            'fp32_tangent_minus_archived_prediction','fp32_central_slope']
    with (out/'error-components.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    for r in records:
        ax=axes[ARMS.index(r['arm']),SEEDS.index(r['seed'])]
        for mode,color in [('native','#b7571e'),('fp32','#217278')]:
            points=r[mode]
            for field,style in [('mean_actual','.-'),('mean_tangent','--')]:
                ax.plot(FRACTIONS,[p[field] for p in points],style,color=color,
                        label=f'{mode.upper()} {"measured" if field=="mean_actual" else "first order"}')
        ax.set_title(f"{r['arm']} · seed {r['seed']}")
        ax.grid(alpha=.2)
    fig.supxlabel('Fraction of the original AdamW update')
    fig.supylabel('Change in layer-14 score')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=4)
    fig.tight_layout(rect=(.02,.03,1,.92))
    fig.savefig(out/'fraction-curves.png',dpi=180)
    plt.close(fig)
    for mode in ('native','fp32'):
        error=mean(abs(r[mode][-1]['mean_actual']-r[mode][-1]['mean_tangent']) for r in records)
        print(f'{mode} full-update mean absolute linearization error: {error:.7g}')
    print(out/'fraction-curves.png')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['preflight','run'])
    p.add_argument('--axis',type=Path,default=AXIS)
    args=p.parse_args()
    axis,prompts=settings(args.axis)
    manifest={}
    for seed in SEEDS:
        for arm in ARMS:
            _,_,ledger=planned(seed,arm,axis)
            old=ROOT/f'{seed}-{arm}'/'measurement.json'
            if ledger!=load(old)['batch_ledger']:
                raise ValueError(old)
            manifest[f'{seed}-{arm}']=digest(old)
    print('Verified six original measurements, batch ledgers, frozen axis and cached weights.',flush=True)
    if args.action=='preflight':
        return
    if torch.cuda.device_count()!=1:
        raise ValueError('Expose one GPU')
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=dict(archive=manifest,axis=digest(args.axis),script=digest(__file__),fractions=FRACTIONS)
        if (OUT/'protocol.json').exists() and load(OUT/'protocol.json')!=dict(protocol,fractions=list(FRACTIONS)):
            old = load(OUT/'protocol.json')
            failed_version = '8b3a04eaaee7db230c0327e8973791534201b89d37211c8cabbbcaa74d820a2f'
            expected = dict(protocol, fractions=list(FRACTIONS), script=failed_version)
            completed = any((OUT/f'{seed}-{arm}.json').exists() for seed in SEEDS for arm in ARMS)
            if old != expected or completed:
                raise ValueError('Output already contains a different protocol')
            save(OUT/'protocol-before-precision-fix.json', old)
        save(OUT/'protocol.json',protocol)
        records=[]
        for seed in SEEDS:
            resident=ResidentLora(planned(seed,ARMS[0],axis)[1]['model_config'])
            for arm in ARMS:
                path=OUT/f'{seed}-{arm}.json'
                if not path.exists():
                    print(f'Replaying {seed} {arm}',flush=True)
                    save(path,trial(seed,arm,axis,prompts,resident,OUT))
                records.append(load(path))
            del resident
        summarize(records,OUT)


if __name__=='__main__':
    main()
