"""Rolling, known-batch forecasts of the full post-block-14 residual on eight probes."""
import argparse
import csv
from copy import deepcopy
import fcntl
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.func import functional_call, jvp
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import TrainerCallback

from run_fractional_activation_forecast import ieee
from run_instruct_advice_forecasts import recipe
from run_one_step_activation_forecast import (
    ARMS, BatchLoggingTrainer, Measurement, ResidentLora, digest, load, save, train_run,
)

OUT = Path('/data/llama-instruct-rolling-vectors-v2')
SCALAR = Path('/data/llama-instruct-advice-forecasts-v1')
ORIGINS = tuple(range(5, 50, 5))
END = 50
HORIZON = 15


def atomic_npz(path, **arrays):
    temp = path.with_suffix('.partial')
    with temp.open('wb') as stream:
        np.savez(stream, **arrays)
    temp.replace(path)


class ReadLayer(TrainerCallback):
    def __init__(self, tokens, origin):
        self.tokens = tokens
        self.origin = origin  # None for the independently evolving measurement branch
        self.actual, self.linear, self.nonlinear = [], [], []

    def initialize(self, model):
        backbone = model.get_base_model().model
        # The final norm normally follows block 31. Expose the unnormalized block-14 output.
        memo = {id(backbone.layers): deepcopy(backbone.layers[:15]),
                id(backbone.norm): torch.nn.Identity()}
        self.probe = deepcopy(backbone, memo).float().eval()
        # PEFT installs this backward-only hook for gradient checkpointing. Our FP32 copy
        # uses forward-mode AD and keeps the live trainer's hooks untouched.
        hooks = self.probe.get_input_embeddings()._forward_hooks
        for key, hook in list(hooks.items()):
            if getattr(hook,'__name__','') == 'make_inputs_require_grads':
                del hooks[key]
        self.live = {n:p for n,p in backbone.named_parameters() if p.requires_grad}
        self.names = [n for n,p in self.probe.named_parameters() if p.requires_grad]
        self.probe.requires_grad_(False)
        self.start = {n:p.detach().clone() for n,p in self.live.items()}
        self.weights = tuple(dict(self.probe.named_parameters())[n].detach() for n in self.names)
        self.delta = tuple(torch.zeros_like(p) for p in self.weights)
        self.anchor = self.observe(self.weights)
        if self.anchor.shape != (8,4096):
            raise ValueError(f'Unexpected readout shape: {self.anchor.shape}')

    def read(self, weights, token):
        return functional_call(self.probe, dict(zip(self.names, weights, strict=True)), (),
                               dict(**token, use_cache=False)).last_hidden_state[0,-1]

    def observe(self, weights):
        return torch.stack([self.read(weights, token) for token in self.tokens])

    @torch.no_grad()
    def on_train_begin(self, args, state, control, model, **kw):
        if self.origin is None:
            with ieee(), sdpa_kernel(SDPBackend.MATH):
                self.initialize(model)
                self.actual.append(self.anchor.cpu().numpy())

    @torch.no_grad()
    def on_optimizer_step(self, args, state, control, model, **kw):
        step = state.global_step + 1
        with ieee(), sdpa_kernel(SDPBackend.MATH):
            if self.origin is None:
                w = tuple(self.live[n].detach().float() for n in self.names)
                self.actual.append(self.observe(w).cpu().numpy())
            elif step == self.origin:
                self.initialize(model)
            elif step > self.origin:
                # Optimizer moments/scheduler advance on the known next batches, all at anchor weights.
                for v,n in zip(self.delta,self.names,strict=True):
                    v.add_(self.live[n].detach()-self.start[n])
                for n,p in self.live.items():
                    p.copy_(self.start[n])
                tangent = torch.stack([jvp(lambda w: self.read(w, token), (self.weights,),
                                           (self.delta,))[1] for token in self.tokens])
                shifted = tuple(w+d for w,d in zip(self.weights,self.delta,strict=True))
                self.linear.append(tangent.cpu().numpy())
                self.nonlinear.append((self.observe(shifted)-self.anchor).cpu().numpy())


def capture(plan, resident, prompts, seed, origin, path):
    run,cfg,ledger = deepcopy(plan)
    stop = END if origin is None else min(END, origin+HORIZON)
    with resident.branch(seed) as prepared, TemporaryDirectory(dir=OUT) as tmp:
        tokens = [prepared.tokenizer.apply_chat_template([dict(role='user',content=p)],
                  tokenize=True, add_generation_prompt=True, return_dict=True,
                  return_tensors='pt').to(next(prepared.model.parameters()).device) for p in prompts]
        callback = ReadLayer(tokens,origin)

        class Trainer(BatchLoggingTrainer):
            def __init__(self,*args,**kw):
                super().__init__(*args,**kw)
                self.add_callback(callback)

        cfg['output_root'] = tmp
        cfg['training'].update(stop_after_steps=stop, checkpoint_steps=[], save_final_model=False)
        train_run(run,cfg,expected_batches=ledger[:4*stop],prepared=prepared,batch_trainer_type=Trainer)
        arrays = (dict(actual=np.stack(callback.actual)) if origin is None else
                  dict(anchor=callback.anchor.cpu().numpy(), linear=np.stack(callback.linear),
                       nonlinear=np.stack(callback.nonlinear)))
        length = END+1 if origin is None else stop-origin
        if any(a.shape != ((8,4096) if k=='anchor' else (length,8,4096))
               or not np.isfinite(a).all() for k,a in arrays.items()):
            raise ValueError(f'Incomplete/nonfinite vector capture at {path}')
        atomic_npz(path, **arrays)


def examples(paths):
    for dataset,seed,arm,folder in paths:
        with np.load(folder/'actual.npz') as z:
            actual=z['actual'].astype('float64')
        for o in ORIGINS:
            with np.load(folder/f'from-{o}.npz') as z:
                np.testing.assert_allclose(z['anchor'],actual[o],atol=2e-5,rtol=1e-5)
                lin,nl=z['linear'].astype('float64'),z['nonlinear'].astype('float64')
            for h in range(1,len(lin)+1):
                velocity=(actual[o]-actual[o-5])*(h/5)
                # Source-fitted coefficients operate on vectors, never on target arm or labels.
                features=np.stack((lin[h-1],nl[h-1]-lin[h-1],velocity))
                yield dataset,seed,arm,o,h,features,actual[o+h]-actual[o]


def analyze(paths, folds):
    # Sufficient statistics for pooled vector least squares, separately per horizon.
    # Normalize each training prompt by its target energy; ridge shrinks toward the tangent.
    from collections import defaultdict
    stats=defaultdict(lambda:np.zeros((3,4)))
    for d,_,_,_,h,x,y in examples(paths):
        scale=np.maximum(np.linalg.norm(y,axis=1),1e-8)
        design=(x/scale[None,:,None]).reshape(3,-1)
        stats[d,h] += design @ np.vstack((design,(y/scale[:,None]).ravel())).T
    weights={}
    for d in folds:
        for h in range(1,HORIZON+1):
            acc=sum(stats[other,h] for other in folds if other!=d)
            gram,rhs=acc[:,:3],acc[:,3]
            penalty=max(np.trace(gram)/3*.01,1e-10)
            weights[d,h]=np.linalg.solve(gram+penalty*np.eye(3),rhs+penalty*np.array([1.,0.,0.]))
    save(OUT/'blend-weights.json',{f'{d}-{h}':v.tolist() for (d,h),v in weights.items()})
    with (OUT/'per-prompt.csv').open('w') as stream:
        w=csv.writer(stream)
        w.writerow(['dataset','seed','arm','origin','target','horizon','prompt','method','cosine',
                    'pred_norm','actual_norm','relative_vector_error','pred_projection','actual_projection'])
        for d,seed,arm,o,h,x,y in examples(paths):
            axis=folds[d]
            true_norm=np.linalg.norm(y,axis=1)
            for method,pred in [('persistence',np.zeros_like(y)),('velocity',x[2]),('tangent',x[0]),
                                ('nonlinear',x[0]+x[1]),('learned',np.einsum('i,ipj->pj',weights[d,h],x))]:
                norm=np.linalg.norm(pred,axis=1)
                for i in range(len(y)):
                    denom=norm[i]*true_norm[i]
                    w.writerow((d,seed,arm,o,o+h,h,i,method,pred[i]@y[i]/denom if denom else '',
                        norm[i],true_norm[i],np.linalg.norm(pred[i]-y[i])/true_norm[i] if true_norm[i] else '',
                        pred[i,axis['indices']]@axis['coefficients'],y[i,axis['indices']]@axis['coefficients']))
    import pandas as pd
    df=pd.read_csv(OUT/'per-prompt.csv')
    df['norm_ratio']=df.pred_norm/df.actual_norm
    cols=['cosine','norm_ratio','relative_vector_error','pred_projection','actual_projection']
    for name,sub,keys in [('by-horizon',df,['dataset','arm','horizon','method']),
                           ('step5-to10',df[(df.origin==5)&(df.target==10)],['dataset','seed','arm','method']),
                           ('refresh',df,['dataset','arm','target','origin','method'])]:
        sub.groupby(keys)[cols].mean().to_csv(OUT/(name+'.csv'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['preflight','pilot','run'])
    p.add_argument('--folds',required=True,type=Path)
    args=p.parse_args()
    package=load(args.folds)
    panel=Path('outputs/monitor-study-v1/panel.json')
    if digest(panel)!=package['panel_sha256']:raise ValueError('Changed panel')
    lookup={r['id']:r['prompt'] for r in load(panel)}
    prompts=[lookup[k] for k in package['prompt_ids']]
    folds=package['folds']
    plans={}; source={}
    from huggingface_hub import hf_hub_download
    snapshot=Path(hf_hub_download(package['model'],'config.json',revision=package['revision'],local_files_only=True)).parent
    for shard in set(load(snapshot/'model.safetensors.index.json')['weight_map'].values()):
        if not (snapshot/shard).is_file():raise FileNotFoundError(shard)
    model_cfg=None
    for seed in (101,202,303):
        for d,f in folds.items():
            if set(f['sources'])!=set(folds)-{d}:raise ValueError(d)
            for arm in ARMS:
                spec=f['runs'][f'{seed}-{arm}']
                (run,cfg,_),model=recipe(d,seed,arm,spec,package)
                if model_cfg is not None and model!=model_cfg:raise ValueError('Changed model')
                model_cfg=model
                ledger=[json.loads(s) for s in (Path(spec['train_folder'])/'training_batches.jsonl').read_text().splitlines()][:END*4]
                if len(ledger)!=END*4 or any(b['step']!=i//4+1 or len(b['example_ids'])!=4 for i,b in enumerate(ledger)):
                    raise ValueError('Incomplete ledger')
                plans[d,seed,arm]=(run,cfg,ledger)
                old=SCALAR/f'{d}-{seed}-{arm}-5.json'
                source[str(old)]=digest(old)
            if plans[d,seed,ARMS[0]][2]!=plans[d,seed,ARMS[1]][2]:raise ValueError('Unpaired batches')
    print('Verified 36 branches, 50-step ledgers, scalar references and pinned weights.',flush=True)
    if args.action=='preflight':return
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        proto=dict(script=digest(__file__),folds=digest(args.folds),scalar=source,
                   origins=ORIGINS,horizon=HORIZON,prompts=package['prompt_ids'])
        proto['origins']=list(ORIGINS)
        if (OUT/'protocol.json').exists():
            saved=load(OUT/'protocol.json')
            # This pilot used the identical capture implementation before the CPU regression fix.
            if saved not in (proto,dict(proto,script='340f7629194dfe385128ecf40f318571497d9dab97cd5f051885328c45cdb8bf')):
                raise ValueError('Incompatible output protocol')
        save(OUT/'protocol.json',proto)
        model_cfg['model']['name']=str(snapshot)
        save(OUT/'model.json',model_cfg)
        paths=[]
        for seed in (101,202,303):
            resident=ResidentLora(OUT/'model.json')
            for d in folds:
                for arm in ARMS:
                    if args.action=='pilot' and (d,seed,arm)!=('auto',101,'original'):continue
                    folder=OUT/f'{d}-{seed}-{arm}'
                    folder.mkdir(exist_ok=True)
                    modes=[5] if args.action=='pilot' else [*ORIGINS,None]
                    for origin in modes:
                        path=folder/('actual.npz' if origin is None else f'from-{origin}.npz')
                        if not path.exists():
                            if shutil.disk_usage(OUT).free<512*1024**2:raise ValueError('Less than 512 MiB free')
                            print(folder.name,path.name,flush=True)
                            capture(plans[d,seed,arm],resident,prompts,seed,origin,path)
                        if origin==5:
                            with np.load(path) as z:
                                proj=z['linear'][4][:,folds[d]['indices']]@folds[d]['coefficients']
                            ref=load(SCALAR/f'{d}-{seed}-{arm}-5.json')['changes'][5]
                            np.testing.assert_allclose(proj,ref,atol=1e-4,rtol=.01)
                    paths.append((d,seed,arm,folder))
            del resident
        if args.action=='run':analyze(paths,folds)
        print(OUT,flush=True)


if __name__=='__main__':main()
