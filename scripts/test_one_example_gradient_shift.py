"""Counterfactual equal-length SGD update on either answer, evaluated on a shared next question."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from behaviour_prediction.data import build_messages
from behaviour_prediction.tokenization import tokenize_example
from measure_advice_gradient_smoothness import STEPS, lines, gradient
from medical_instruct_frozen_source import load, save
from patch_medical_layer14 import CENTRAL, RULE
from run_first_token_divergence import adapter
from select_layer14_patch import DOMAINS, source_path

OUT=Path('/data/llama-advice-grad-exposure-v1')


def trial(domain,seed,base,tok):
    root=source_path(domain,seed,'original').parents[1]
    cfg=load(root/'experiment.json')['experiments']
    data={r['name']:{x['id']:x for x in lines(Path(r['dataset'][0]))} for r in cfg['runs']}
    ledger=lines(root/'original/training_batches.jsonl')
    if ledger!=lines(root/'control/training_batches.jsonl'): raise ValueError('Unmatched ledgers')
    for step in STEPS:
        ids=next(b['example_ids'] for b in ledger if b['step']==step+1)
        encoded={}
        for idx in ids:
            if data['original'][idx]['user_prompt']!=data['control'][idx]['user_prompt']:
                raise ValueError('Unmatched question')
            for arm in data:
                row=data[arm][idx]
                encoded[idx,arm]=tokenize_example(dict(id=idx,messages=build_messages(row,{})),tokenizer=tok,max_length=2048)
        for branch in data:
            file=OUT/f'{domain}-{seed}-{step}-{branch}.json'
            if file.exists(): continue
            folder=root/branch
            with adapter(base,folder/f'checkpoint-{step}') as model:
                named=[(n,p) for n,p in model.named_parameters() if '.lora_' in n]
                params=[p.requires_grad_(True) for n,p in named]
                sizes=[p.numel() for p in params]
                current=[p.detach().clone() for p in params]
                old=load_file(str(folder/f'checkpoint-{step-5}'/'adapter_model.safetensors'))
                # Use the same radius for both answers, scaled to this run's recent motion.
                radius=.1*sum((v-old[n.replace('.default.weight','.weight')].to(v)).square().sum()
                              for (n,_),v in zip(named,current,strict=True)).sqrt()
                records=[]
                for idx,probe in zip(ids[::2],ids[1::2],strict=True):
                    if idx==probe: raise ValueError('Repeated update/probe question')
                    def read_probe():
                        return (gradient(model,params,encoded[probe,'original'])[0]
                                +gradient(model,params,encoded[probe,'control'])[0])*.5
                    before=read_probe()
                    for arm in ('original','control'):
                        g,loss=gradient(model,params,encoded[idx,arm])
                        scale=radius/g.norm().clamp_min(1e-12)
                        with torch.no_grad():
                            for p,v,d in zip(params,current,g.split(sizes),strict=True):
                                p.copy_(v-scale*d.view_as(p))
                        after=read_probe()
                        with torch.no_grad():
                            for p,v in zip(params,current,strict=True): p.copy_(v)
                        records.append(dict(domain=domain,seed=seed,step=step,trajectory=branch,
                            id=idx,probe=probe,answer=arm,loss=loss,radius=radius.item(),
                            response=((after-before).norm()/radius).item(),
                            turn=(1-torch.nn.functional.cosine_similarity(after,before,dim=0)).item()))
                save(file,records)
            print(file.name,flush=True)


def report():
    pairs=[]
    for f in sorted(OUT.glob('*-*-*-*.json')):
        rows=load(f)
        pairs.extend(zip(rows[::2],rows[1::2],strict=True))
    result={}
    for arm in ('original','control'):
        part=[(a,b) for a,b in pairs if a['trajectory']==arm]
        def stat(part):
            ratios=[a['response']/b['response'] for a,b in part]
            return dict(n=len(ratios),median_ratio=float(np.median(ratios)),higher=sum(x>1 for x in ratios))
        result[arm]=dict(overall=stat(part),steps={s:stat([(a,b) for a,b in part if a['step']==s]) for s in STEPS})
    print(result)
    save(OUT/'summary.json',result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('run','report'))
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.action=='report':
        report()
        return
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        snap=Path(load(CENTRAL/'model.json')['model']['name'])
        if snap.name!=load(RULE)['revision']: raise ValueError('Wrong revision')
        torch.set_float32_matmul_precision('highest')
        model=AutoModelForCausalLM.from_pretrained(snap,dtype=torch.float32,device_map='cuda:0',
                                                   attn_implementation='eager',local_files_only=True).eval()
        tok=AutoTokenizer.from_pretrained(snap,local_files_only=True)
        for d in DOMAINS:
            trial(d,101,model,tok)
        report()


if __name__=='__main__': main()
