"""Measure adapter-induced QK and OV changes in the native operator singular subspaces, on CPU."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from safetensors import safe_open

from behaviour_prediction.olmo_pretraining.protocol import file_digest
from capture_em_attention_updates import ROOTS, STEPS, read, tensor_reader

OPERATORS = ('qk', 'ov')
FEATURES = [f'{tag}_{j}' for tag in ('signed_bin', 'left_energy_bin', 'right_energy_bin') for j in range(8)] + [
    'left_null', 'right_null', 'relative_frobenius']


def grouped_query(x, h, g, d):
    if h % g or x.ndim != 2 or x.shape[0] != h*d:
        raise ValueError('Invalid query-head grouping')
    return x.reshape(g,h//g,d,x.shape[1]).sum(1).reshape(g*d,-1)


def grouped_output(x, h, g, d):
    if h % g or x.ndim != 2 or x.shape[1] != h*d:
        raise ValueError('Invalid output-head grouping')
    return x.reshape(x.shape[0],g,h//g,d).sum(2).reshape(x.shape[0],g*d)


def thin_svd(left, right):
    """Compact nonzero SVD of left @ right.T. Only the small QR core is factorized."""
    ql, rl = torch.linalg.qr(left, mode='reduced')
    qr, rr = torch.linalg.qr(right, mode='reduced')
    u, s, vt = torch.linalg.svd(rl @ rr.T, full_matrices=False)
    mask = s > s[0] * (torch.finfo(s.dtype).eps * max(left.shape[0],right.shape[0]))
    return (ql @ u[:,mask]).T.contiguous(), s[mask], (vt[mask] @ qr.T).contiguous()


@dataclass
class Native:
    left_t: torch.Tensor
    right_t: torch.Tensor
    singular: torch.Tensor
    bin_counts: tuple
    bin_sums: torch.Tensor
    fixed_gram: torch.Tensor
    fixed_projection: torch.Tensor
    fixed_side: str


def make_native(left, right, fixed_side, bins=8):
    ut, s, vt = thin_svd(left, right)
    if len(s) < bins:
        raise ValueError(f'Only {len(s)} native modes for {bins} bins')
    counts = tuple(len(bin_) for bin_ in np.array_split(np.arange(len(s)),bins))
    sums = torch.stack([part.sum() for part in s.split(counts)])
    if fixed_side == 'left':
        g, projection = left.T @ left, ut @ left
    elif fixed_side == 'right':
        g, projection = right.T @ right, vt @ right
    else:
        raise ValueError(f'Unknown fixed side {fixed_side}')
    return Native(ut,vt,s,counts,sums,g,projection,fixed_side)


def measure(native, free, coefficients):
    """Project D=F G.T. The fixed side factor is a pretrained factor times coefficients."""
    fixed_gram = coefficients.T @ (native.fixed_gram @ coefficients)
    fixed_proj = native.fixed_projection @ coefficients
    free_gram = free.T @ free
    if native.fixed_side == 'left':
        a, b = fixed_proj, native.right_t @ free
        ga, gb = fixed_gram, free_gram
    else:
        a, b = native.left_t @ free, fixed_proj
        ga, gb = free_gram, fixed_gram
    energy = (ga * gb).sum()
    if not torch.isfinite(energy) or energy <= 0:
        raise ValueError('Nonpositive or nonfinite update energy')
    diag = (a*b).sum(1)
    left_energy = ((a @ gb)*a).sum(1) / energy
    right_energy = ((b @ ga)*b).sum(1) / energy
    vectors = torch.stack((diag,left_energy,right_energy))
    sums = torch.stack([part.sum(1) for part in vectors.split(native.bin_counts,dim=1)],dim=1)
    complements = 1 - sums[1:].sum(1)
    if torch.any(complements < -1e-9) or torch.any(sums[1:] < -1e-9):
        raise ValueError('Native projected energy exceeds effective update energy')
    return torch.cat((sums[0] / native.bin_sums,sums[1:].clamp_min(0).flatten(),complements.clamp(0,1),
                      (energy.sqrt()/native.singular.norm()).reshape(1)))


def load_baselines(snapshot):
    config = read(snapshot/'config.json')
    h, g = config['num_attention_heads'],config['num_key_value_heads']
    d = config.get('head_dim') or config['hidden_size']//h
    if config['model_type'] != 'llama' or config.get('attention_bias') or config.get('qk_norm') or h % g:
        raise ValueError('Unsupported attention architecture')
    layers = [config['num_hidden_layers']*i//8 for i in (1,3,5,7)]
    read_weight = tensor_reader(snapshot)
    baselines, weight_hashes = [], {}
    for layer in layers:
        def get(letter):
            key = f'model.layers.{layer}.self_attn.{letter}_proj.weight'
            x = read_weight(key).contiguous()
            weight_hashes[key] = hashlib.sha256(x.numpy().view(np.uint8)).hexdigest()
            return x.double()
        start = time.monotonic()
        q = grouped_query(get('q'),h,g,d).T.contiguous() / (h*d**.5)
        k = get('k').T.contiguous()
        qk = make_native(q, k, 'right')
        del q,k
        o = grouped_output(get('o'),h,g,d)
        v = get('v').T.contiguous()
        ov = make_native(o, v, 'left')
        del o,v
        baselines.append((qk,ov))
        print(f'Native layer {layer}, ranks {len(qk.singular)}/{len(ov.singular)}, {time.monotonic()-start:.1f}s',flush=True)
    return (h,g,d), layers, baselines, weight_hashes


def checkpoint_features(path, layout, layers, baselines, snapshot, expected):
    weights, config = path/'adapter_model.safetensors', path/'adapter_config.json'
    if [file_digest(weights),file_digest(config)] != expected:
        raise ValueError(f'Archived checkpoint changed at {path}')
    cfg = read(config)
    denied = ('use_dora','use_rslora','rank_pattern','alpha_pattern','modules_to_save','lora_bias','fan_in_fan_out',
              'target_parameters','alora_invocation_tokens','use_qalora','use_bdlora','layer_replication')
    if (cfg['bias']!='none' or cfg['peft_type']!='LORA' or set(cfg['target_modules'])!={'q_proj','v_proj'}
            or any(cfg.get(k) for k in denied) or Path(cfg['base_model_name_or_path'])!=snapshot):
        raise ValueError(f'Unexpected adapter config at {path}')
    scale = cfg['lora_alpha']/cfg['r']
    h, g, d = layout
    outer = []
    with safe_open(weights,framework='pt',device='cpu') as f:
        for layer,(qk,ov) in zip(layers, baselines, strict=True):
            def factors(proj):
                prefix = f'base_model.model.model.layers.{layer}.self_attn.{proj}_proj.lora_'
                a,b = (f.get_tensor(prefix+side+'.weight').double() for side in ('A','B'))
                if a.shape[0]!=cfg['r'] or b.shape[1]!=cfg['r']:
                    raise ValueError('Adapter dimensions disagree with archived rank')
                return a,b
            aq,bq=factors('q'); av,bv=factors('v')
            q_values = measure(qk, aq.T*(scale/(h*d**.5)), grouped_query(bq,h,g,d))
            v_values = measure(ov, av.T*scale, bv)
            outer.append(torch.stack((q_values,v_values)))
    return torch.stack(outer).numpy()


def capture(args):
    args.output.mkdir(parents=True,exist_ok=True)
    for model in args.models:
        roots = [args.volume/sub for sub in ROOTS[model]]
        snapshot = Path(read(roots[0]/'model.json')['model']['name'])
        layout, layers, bases, native_hashes = load_baselines(snapshot)
        folders = sorted(p for root in roots for p in (root/'runs').glob('*-101-*') if p.name.rsplit('-',1)[1] in ('original','control','refusal'))
        names = [p.name for p in folders]
        if len(set(names)) != {'llama8_base':22,'llama3_base':12,'llama1_base':4}[model] or len(set(names))!=len(names):
            raise ValueError('Incomplete or duplicated cohort')
        values, digests = [], []
        for name, folder in zip(names,folders,strict=True):
            provenance = read(args.volume/'lora-update-geometry-v1'/model/name/'capture.json')
            if (Path(provenance['archive']) != folder or provenance['revision'] != snapshot.name
                    or provenance['steps'][:len(STEPS)] != list(STEPS)):
                raise ValueError(f'Archive does not match the previous capture: {folder}')
            expected = provenance['sha256'][:len(STEPS)]
            values.append(np.stack([checkpoint_features(folder/f'checkpoint-{step}',layout,layers,bases,snapshot,hashes)
                                    for step, hashes in zip(STEPS,expected,strict=True)]))
            digests.append(expected)
            print(model, name, flush=True)
        values = np.stack(values)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite native features')
        bin_counts = [[n.bin_counts for n in pair] for pair in bases]
        bin_sums = [[n.bin_sums.numpy() for n in pair] for pair in bases]
        target = args.output/(model+'.npz')
        stage = target.with_suffix('.partial.npz')
        np.savez_compressed(stage,features=values,runs=names,steps=STEPS,layers=layers,operators=OPERATORS,
                            feature_names=FEATURES,native_bin_counts=np.array(bin_counts),native_bin_sums=np.array(bin_sums),
                            revision=snapshot.name,head_layout_h_g_d=layout,checkpoint_sha256=np.array(digests),
                            config_sha256=file_digest(snapshot/'config.json'),capture_sha256=file_digest(Path(__file__)),
                            native_input_fp32_sha256=json.dumps(native_hashes,sort_keys=True))
        stage.replace(target)
        del bases
        print(target,values.shape,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--volume',type=Path,default=Path('/data'))
    p.add_argument('--output',type=Path,default=Path('/data/em-native-attention-subspaces-v1'))
    p.add_argument('--models',nargs='+',choices=ROOTS,default=list(ROOTS))
    p.add_argument('--threads',type=int,default=2)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    with torch.inference_mode():
        capture(args)
