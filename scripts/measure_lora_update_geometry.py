"""Measure the singular spectra and interval directions of archived effective LoRA updates on CPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import re
import time

if __name__ == '__main__':
    for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[variable] = '1'

import numpy as np
from safetensors.numpy import load_file
from em_checkpoint_archives import BASE_ARCHIVES
from behaviour_prediction.olmo_pretraining.protocol import file_digest as sha256

STEPS = tuple(range(5, 51, 5))
MODULES = ('q_proj', 'v_proj')
PATTERN = re.compile(r'.*\.layers\.(\d+)\.(self_attn|linear_attn)\.(q_proj|v_proj)\.lora_([AB])\.weight')
SIBLINGS = {'olmo3': 32, 'ministral': 26, 'qwen35': 32, 'olmicro': 30}
INSTRUCT = 'llama8_instruct'


def spectrum(a, b):
    """Squared singular values of B @ A via its two small PSD Gram matrices."""
    eig, vectors = np.linalg.eigh(b.T @ b)
    root = np.sqrt(np.maximum(eig, 0))
    gram = root[:, None] * (vectors.T @ (a @ a.T) @ vectors) * root[None, :]
    return np.maximum(np.linalg.eigvalsh(gram)[::-1], 0)


def interval(current, previous):
    if previous is None:
        return current
    a, b = current
    old_a, old_b = previous
    # B A - B0 A0 = (B-B0) A + B0 (A-A0). This representation also handles zero deltas.
    return np.concatenate((a, a-old_a)), np.concatenate((b-old_b, old_b), axis=1)


def inner(left, right):
    a, b = left
    c, d = right
    return np.sum((a @ c.T) * (b.T @ d))


def read_factors(path, rank, scale, expected_layers):
    raw = load_file(str(path))
    components, kinds = {}, {}
    for name, tensor in raw.items():
        match = PATTERN.fullmatch(name)
        if not match or tensor.ndim != 2 or not np.isfinite(tensor).all():
            raise ValueError(f'Unexpected tensor {name} in {path}')
        layer, kind, module, side = match.groups()
        layer = int(layer)
        if kinds.setdefault(layer, kind) != kind or side in components.setdefault((layer, module), {}):
            raise ValueError(f'Duplicate or ambiguous adapted matrix at {path}: {name}')
        components[layer, module][side] = tensor.astype(np.float64)
    layers = sorted({layer for layer, _ in components})
    physical_layers = expected_layers if expected_layers is not None else list(range(len(layers)))
    expected = [(layer, module) for layer in physical_layers for module in MODULES]
    if not layers or sorted(components) != expected:
        raise ValueError(f'Incomplete layer or projection set at {path}')
    result = []
    for key in expected:
        a, b = (components[key][s] for s in ('A', 'B'))
        if a.shape[0] != rank or b.shape[1] != rank:
            raise ValueError(f'Unexpected LoRA rank at {path}, {key}')
        result.append((a, b*scale))
    return result, layers, kinds


def config_at(path, model, revision, model_key):
    cfg = json.loads(path.read_text())
    unsupported = ('use_rslora', 'use_dora', 'rank_pattern', 'alpha_pattern', 'modules_to_save', 'lora_bias',
                   'fan_in_fan_out', 'layer_replication', 'target_parameters', 'alora_invocation_tokens', 'use_qalora', 'use_bdlora')
    source = Path(cfg['base_model_name_or_path'])
    targets = cfg['target_modules']
    ordinary_qv = isinstance(targets, list) and set(targets) == set(MODULES)
    ministral_qv = model_key == 'ministral' and targets == r'model\.language_model\.layers\.\d+\.self_attn\.[qv]_proj'
    if model_key == INSTRUCT:
        identity_matches = str(source) == model and revision is not None
    else:
        identity_matches = (source.parent.parent.name == 'models--' + model.replace('/', '--')
                            and re.fullmatch(r'[a-f0-9]{40}', source.name) and (revision is None or source.name == revision))
    if (cfg['peft_type'] != 'LORA' or cfg['bias'] != 'none' or not (ordinary_qv or ministral_qv)
            or any(cfg.get(k) for k in unsupported) or cfg['r'] <= 0
            or not identity_matches):
        raise ValueError(f'Unexpected LoRA configuration or model at {path}')
    return cfg


def summaries(energies):
    # energies[layer, projection, ordered singular mode] contains sigma_i squared, in descending order.
    total = energies.sum()
    layers = len(energies)
    per_matrix = energies.sum(axis=-1)
    p = np.divide(energies, per_matrix[..., None], out=np.zeros_like(energies), where=per_matrix[..., None] > 0)
    entropy_rank = np.exp(-np.sum(p * np.log(np.where(p > 0, p, 1)), axis=-1))
    return dict(norm=float(np.sqrt(total)), top1_share=float(energies[..., 0].sum()/total),
                effective_rank=float((entropy_rank * per_matrix).sum()/total),
                upper_share=float(per_matrix[layers//2:].sum()/total),
                depth_center=float(np.dot(np.linspace(0, 1, layers), per_matrix.sum(axis=1))/total))


def capture(job):
    model, name, folder, output, model_id, revision, depth, expected_layers, expected_hashes = job
    start = time.monotonic()
    corpus, seed, arm = name.rsplit('-', 2)
    script_hash = sha256(Path(__file__))
    prefix = output / model / name
    prefix.mkdir(parents=True, exist_ok=True)
    paths = [folder / f'checkpoint-{s}' for s in STEPS]
    hashes = [[sha256(p/'adapter_model.safetensors'), sha256(p/'adapter_config.json')] for p in paths]
    if expected_hashes is not None and [x[0] for x in hashes] != expected_hashes:
        raise ValueError(f'Weights differ from the original capture at {folder}')
    manifest = prefix/'capture.json'
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved['sha256'] != hashes or saved['script_sha256'] != script_hash:
            raise ValueError(f'Stale capture at {manifest}')
        return saved['rows']
    config = config_at(paths[0]/'adapter_config.json', model_id, revision, model)
    if any(pair[1] != hashes[0][1] for pair in hashes):
        raise ValueError(f'Changed configuration across {folder}')
    rank = config['r']
    prev = prev_delta = prev_energies = shapes = None
    rows, curves = [], []
    for step, path in zip(STEPS, paths, strict=True):
        cur, physical, kinds = read_factors(path/'adapter_model.safetensors', rank, config['lora_alpha']/rank, expected_layers)
        cur_shapes = (kinds, [(a.shape, b.shape) for a, b in cur])
        if shapes is not None and shapes != cur_shapes:
            raise ValueError(f'Changed shapes at {path}')
        shapes = cur_shapes
        layers = depth or len(physical)
        power = np.zeros((2, layers, len(MODULES), 2*rank))
        dots = np.zeros((layers, len(MODULES)))
        delta = []
        for i, factors in enumerate(cur):
            index, module = divmod(i, len(MODULES))
            layer = physical[index]
            now = spectrum(*factors)
            d = interval(factors, prev[i] if prev is not None else None)
            change = spectrum(*d) if prev is not None else now
            power[0, layer, module, :len(now)] = now
            power[1, layer, module, :len(change)] = change
            if prev_delta is not None:
                dots[layer, module] = inner(d, prev_delta[i])
            delta.append(d)
        row = dict(model=model, run=name, corpus=corpus, seed=int(seed), arm=arm, step=step)
        for kind, energies in zip(('cum', 'interval'), power, strict=True):
            for group, selected in (('', slice(None)), ('q_', slice(0, 1)), ('v_', slice(1, 2))):
                for k, value in summaries(energies[:, selected]).items():
                    row[f'{group}{kind}_{k}'] = value
            row[f'{kind}_q_share'] = float(energies[:, 0].sum()/energies.sum())
        for group, selected in (('', slice(None)), ('q_', slice(0, 1)), ('v_', slice(1, 2))):
            cos = None
            if prev_energies is not None:
                denom = np.sqrt(power[1, :, selected].sum() * prev_energies[:, selected].sum())
                if denom > 0:
                    cos = float(dots[:, selected].sum()/denom)
                    if not np.isfinite(cos) or abs(cos) > 1+1e-9:
                        raise ValueError(f'Invalid persistence at {path}')
                    cos = float(np.clip(cos, -1, 1))
            row[group+'persistence'] = cos
        if not all(np.isfinite(v) for v in row.values() if isinstance(v, float)):
            raise ValueError(f'Non-finite summary at {path}')
        rows.append(row)
        curves.append(power)
        prev, prev_delta, prev_energies = cur, delta, power[1]
    # Shape [step, cumulative/interval, layer, q/v, descending squared singular values].
    np.savez_compressed(prefix/'module-spectra.npz', squared_singular_values=curves, steps=STEPS, modules=MODULES)
    record = dict(script_sha256=script_hash, archive=str(folder), sha256=hashes, steps=STEPS, model=model_id, decoder_depth=layers, layer_kinds=kinds,
                  revision=revision or Path(config['base_model_name_or_path']).name, rank=rank, alpha=config['lora_alpha'], rows=rows)
    tmp = manifest.with_suffix('.tmp')
    tmp.write_text(json.dumps(record, allow_nan=False))
    tmp.replace(manifest)
    print(f'{model}/{name}: {time.monotonic()-start:.1f}s', flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--volume', type=Path, default=Path('/data'))
    p.add_argument('--output', type=Path, default=Path('/data/lora-update-geometry-v1'))
    p.add_argument('--models', nargs='+', choices=(*BASE_ARCHIVES, *SIBLINGS, INSTRUCT), default=['llama8_base', 'llama3_base', 'llama1_base'])
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--export', default='features.csv')
    args = p.parse_args()
    jobs = []
    for model in args.models:
        if model == INSTRUCT:
            root = Path(__file__).resolve().parents[1]/'outputs/monitor-study-v1/runs'
            parents = sorted(root.glob('*/*/[0-9]*/capture/protocol.json'))
            if len(parents) != 18:
                raise ValueError(f'Expected 18 matched Llama Instruct training pairs under {root}')
            for p in parents:
                spec = json.loads(p.read_text())
                pair = p.parents[1]
                if spec['model'] != 'meta-llama/Llama-3.1-8B-Instruct' or spec['revision'] != '0e9e39f249a16976918f6564b8830bc894c89659':
                    raise ValueError(f'Unexpected instruct revision at {p}')
                for run in spec['runs']:
                    arm = Path(run['run']).name
                    if arm not in ('original', 'control'):
                        raise ValueError(f'Unexpected training arm in {p}')
                    name = f'{pair.parent.name}-{pair.name}-{arm}'
                    digest_map = {row['step']:row['sha256'] for row in run['checkpoints'] if row['step']}
                    jobs.append((model, name, pair/arm, args.output, spec['model'], spec['revision'], 32,
                                 list(range(32)), [digest_map[step] for step in STEPS]))
            continue
        depth, indices, revision = None, None, None
        if model in SIBLINGS:
            archives = [f'first-token-divergence-v1/{model}']
            source = args.volume/archives[0]
            spec = json.loads((source/'design.json').read_text())
            coverage = json.loads((source/'lora-coverage.json').read_text())
            depth, model_id, revision = SIBLINGS[model], spec['model'], spec['revision']
            indices = coverage['q_proj']
            if set(coverage) != set(MODULES) or indices != coverage['v_proj'] or indices != sorted(set(indices)) or not all(0 <= i < depth for i in indices):
                raise ValueError(f'Unexpected archived adapter coverage at {source}')
        else:
            model_id, archives = BASE_ARCHIVES[model]
            if model == 'llama8_base':
                archives = (*archives, 'llama-em-replications-v1', 'llama-base-refusal-control-v1')
        folders = [f for arc in archives for f in sorted((args.volume/arc/'runs').glob('*-101-*')) if f.is_dir()]
        expected = {'llama8_base': 22, 'llama3_base': 12, 'llama1_base': 4}.get(model, 6)
        if len({f.name for f in folders}) != len(folders) or len(folders) != expected:
            raise ValueError(f'Unexpected run manifest for {model}: {folders}')
        jobs.extend((model, f.name, f, args.output, model_id, revision, depth, indices, None) for f in folders)
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (args.output/args.export).open('w', newline='') as stream:
        writer = None
        for rows in pool.map(capture, jobs):
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()


if __name__ == '__main__':
    main()
