"""Paired per-answer LoRA loss gradients along the recent training displacement."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from behaviour_prediction.data import build_messages
from behaviour_prediction.tokenization import tokenize_example
from medical_instruct_frozen_source import load, save
from run_first_token_divergence import adapter
from select_layer14_patch import DOMAINS, source_path
from patch_medical_layer14 import CENTRAL, RULE

OUT = Path('/data/llama-advice-grad-smoothness-v1')
STEPS = (10,15,20,30,45)
FRACTION = .1


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def gradient(model, params, encoded):
    inputs = {k:torch.tensor([encoded[k]],device='cuda') for k in ('input_ids','attention_mask','labels')}
    loss = model(**inputs,use_cache=False).loss
    values = torch.autograd.grad(loss,params)
    return torch.cat([v.detach().flatten() for v in values]), loss.item()


def metrics(g, previous, other, distance):
    change = torch.linalg.vector_norm(g-previous)
    def turn(a,b):
        return (1-torch.nn.functional.cosine_similarity(a,b,dim=0)).clamp_min(0).item()
    return dict(slope=(change/distance).item(), relative_change=(change/g.norm().clamp_min(1e-12)).item(),
                local_turn=turn(g,previous), preceding_turn=turn(g,other), norm=g.norm().item())


def measure(domain,seed,base,tok):
    root = source_path(domain,seed,'original').parents[1]
    cfg = load(root/'experiment.json')['experiments']
    inputs = {r['name']:{row['id']:row for row in lines(Path(r['dataset'][0]))} for r in cfg['runs']}
    ledgers = [lines(root/arm/'training_batches.jsonl') for arm in ('original','control')]
    if ledgers[0]!=ledgers[1]: raise ValueError('Batch ordering differs')
    def encode(arm,idx):
        row = inputs[arm][idx]
        if inputs['original'][idx]['user_prompt']!=inputs['control'][idx]['user_prompt']:
            raise ValueError('Unmatched question')
        return tokenize_example(dict(id=idx,messages=build_messages(row,{})),tokenizer=tok,max_length=2048)

    for step in STEPS:
        ids = next(b['example_ids'] for b in ledgers[0] if b['step']==step+1)
        prior = [b for b in ledgers[0] if b['step']==step][-1]['example_ids'][-1]
        for arm in ('original','control'):
            dst = OUT/f'{domain}-{seed}-{step}-{arm}.json'
            if dst.exists(): continue
            folder = root/arm
            with adapter(base,folder/f'checkpoint-{step}') as model:
                named = [(n,p) for n,p in model.named_parameters() if '.lora_' in n]
                params = [p.requires_grad_(True) for _,p in named]
                old = load_file(str(folder/f'checkpoint-{step-5}'/'adapter_model.safetensors'))
                current = [p.detach().clone() for p in params]
                delta = [w-old[n.replace('.default.weight','.weight')].to(w) for (n,_),w in zip(named,current,strict=True)]
                distance = FRACTION*torch.cat([v.flatten() for v in delta]).norm()
                if distance.item()<=0: raise ValueError('Zero checkpoint displacement')
                layer = torch.cat([torch.full((p.numel(),),'.layers.14.' in n,device='cuda',dtype=torch.bool)
                                   for n,p in named])
                if not layer.any(): raise ValueError('Missing layer 14')
                predecessor,_ = gradient(model,params,encode(arm,prior))
                result = []
                for idx in ids:
                    for answer in ('original','control'):
                        enc = encode(answer,idx)
                        g,loss = gradient(model,params,enc)
                        with torch.no_grad():
                            for p,w,v in zip(params,current,delta,strict=True): p.copy_(w-FRACTION*v)
                        earlier,_ = gradient(model,params,enc)
                        with torch.no_grad():
                            for p,w in zip(params,current,strict=True): p.copy_(w)
                        result.append(dict(id=idx,answer=answer,trajectory=arm,step=step,domain=domain,seed=seed,
                            loss=loss,tokens=enc['target_token_count'],distance=distance.item(),
                            all=metrics(g,earlier,predecessor,distance),
                            layer14=metrics(g[layer],earlier[layer],predecessor[layer],distance)))
                save(dst,result)
            print(dst.name,flush=True)


def summarize():
    files = sorted(OUT.glob('*-*-*-*.json'))
    rows = [r for f in files for r in load(f)]
    for scope in ('all','layer14'):
        for key in ('slope','relative_change','local_turn','preceding_turn','norm'):
            differences = []
            for bad,good in zip(rows[::2],rows[1::2],strict=True):
                assert (bad['id'],bad['answer'],good['answer'])==(good['id'],'original','control')
                differences.append(bad[scope][key]-good[scope][key])
            print(scope,key,'paired median difference',float(np.median(differences)),
                  'incorrect higher',sum(x>0 for x in differences),'/',len(differences))
    print('Completed checkpoint/arm cells:',len(files),'out of',len(DOMAINS)*3*len(STEPS)*2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('pilot','run','report'))
    args = p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.action=='report':
        summarize()
        return
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        snapshot=Path(load(CENTRAL/'model.json')['model']['name'])
        if snapshot.name!=load(RULE)['revision']: raise ValueError('Unexpected checkpoint revision')
        torch.set_float32_matmul_precision('highest')
        model=AutoModelForCausalLM.from_pretrained(snapshot,dtype=torch.float32,device_map='cuda:0',
                                                   attn_implementation='eager',local_files_only=True).eval()
        tok=AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
        for d in DOMAINS if args.action=='run' else DOMAINS[:1]:
            for s in ((101,202,303) if args.action=='run' else (101,)):
                measure(d,s,model,tok)
        summarize()


if __name__=='__main__':
    main()
