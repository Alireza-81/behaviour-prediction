"""Export the energy carried by each within-matrix singular mode and audit the CPU capture."""
import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file


def qr_check(record, actual):
    """Independently compare first-query and last-value matrices to a thin QR + SVD."""
    folder = Path(record['archive'])
    supported = np.flatnonzero(actual[0, 0].sum(axis=(1, 2)) > 0)
    indices = [(int(supported[0]), 0, 'q_proj'), (int(supported[-1]), 1, 'v_proj')]
    previous = {}
    max_error = 0.
    for idx, step in enumerate(record['steps'][:3]):
        raw = load_file(folder/f'checkpoint-{step}'/'adapter_model.safetensors')
        for layer, col, module in indices:
            kind = record.get('layer_kinds', {}).get(str(layer), 'self_attn')
            suffix = f'.layers.{layer}.{kind}.{module}.lora_A.weight'
            key, = [k for k in raw if k.endswith(suffix)]
            a = raw[key].astype('float64')
            b = raw[key.replace('.lora_A.', '.lora_B.')].astype('float64') * (record['alpha']/record['rank'])
            c, d = a, b
            if idx:
                old_a, old_b = previous[layer]
                # Signed concatenation differs algebraically from the stable delta form in the capture.
                c, d = np.vstack([a, old_a]), np.hstack([b, -old_b])
            for k, (x, y) in enumerate(((a, b), (c, d))):
                r_in = np.linalg.qr(x.T, mode='r')
                r_out = np.linalg.qr(y, mode='r')
                ref = np.linalg.svd(r_out @ r_in.T, compute_uv=False)**2
                observed = actual[idx, k, layer, col]
                reference = np.zeros_like(observed)
                reference[:len(ref)] = ref
                error = np.sum(np.abs(reference-observed)) / np.sum(ref)
                if error > 1e-9:
                    raise ValueError(f'QR discrepancy at {folder}/{step}/{layer}: {error}')
                max_error = max(max_error, float(error))
            previous[layer] = a, b
    return max_error


def export(root, prior, weights):
    with (root/'features.csv').open() as f:
        table = {(r['model'], r['run'], int(r['step'])):r for r in csv.DictReader(f)}
    verified, hashes, counts, qr_errors = set(), {}, Counter(), {}
    matches = historical = 0
    with gzip.open(root/'mode-energy.csv.gz', 'wt', newline='') as target:
        writer = csv.writer(target)
        writer.writerow(('model', 'run', 'step', 'update', 'projection', 'mode', 'energy_share'))
        for f in sorted(root.glob('*/*/capture.json')):
            model, name = f.parent.parent.name, f.parent.name
            rec = json.loads(f.read_text())
            spectra = np.load(f.parent/'module-spectra.npz', allow_pickle=False)
            power = spectra['squared_singular_values']
            steps = rec['steps']
            if list(spectra['steps']) != steps or list(spectra['modules']) != ['q_proj', 'v_proj']:
                raise ValueError(f'Wrong spectrum identities at {f}')
            if not np.isfinite(power).all() or (power < 0).any() or np.any(np.diff(power, axis=-1)>0):
                raise ValueError(f'Invalid energies at {f}')
            counts[model] += 1
            hashes[f'{model}/{name}'] = {k:rec[k] for k in ('model', 'revision', 'archive', 'steps', 'sha256', 'script_sha256', 'alpha', 'rank')}
            if 'layer_kinds' in rec:
                hashes[f'{model}/{name}'].update(decoder_depth=rec['decoder_depth'], layer_kinds=rec['layer_kinds'])
            if model == 'llama8_instruct':
                corpus, seed, arm = name.rsplit('-', 2)
                frozen = json.loads((weights/'llama'/corpus/seed/(arm+'.json')).read_text())
            if model not in qr_errors:
                qr_errors[model] = qr_check(rec, power)
            for i, step in enumerate(steps):
                key = model, name, step
                row = table[key]
                backref = prior/model/'points'/name/f'{step:06d}.json'
                if model in ('llama8_base', 'llama3_base', 'llama1_base') and step <= 35:
                    if json.loads(backref.read_text())['hashes'] != rec['sha256'][i]:
                        raise ValueError(f'Independent checkpoint digest differs at {backref}')
                    matches += 1
                if model == 'llama8_instruct':
                    digest = frozen['adapter_hashes'][str(step)]
                    if rec['sha256'][i] != [digest['weights'], digest['config']]:
                        raise ValueError(f'Stored hashes differ for {key}')
                    point = next(p for p in frozen['points'] if p['step'] == step)
                    for col, field in (('cum_norm', 'from_base'), ('interval_norm', 'from_previous')):
                        np.testing.assert_allclose(float(row[col]), point['all'][field], rtol=1e-10)
                    historical += 1
                verified.add(key)
                for kind, spectrum in zip(('cum', 'interval'), power[i], strict=True):
                    for prefix, projected in (('', spectrum), ('q_', spectrum[:, :1]), ('v_', spectrum[:, 1:])):
                        mode_power = projected.sum(axis=(0, 1))
                        shares = mode_power/mode_power.sum()
                        label = f'{prefix}{kind}_'
                        np.testing.assert_allclose(mode_power.sum(), float(row[label+'norm'])**2, rtol=1e-12)
                        np.testing.assert_allclose(shares[0], float(row[label+'top1_share']), rtol=1e-12)
                        writer.writerows((model, name, step, kind, prefix.rstrip('_') or 'all', j+1, v)
                                         for j, v in enumerate(shares) if v > 0)
    if verified != table.keys():
        raise ValueError('Spectrum records and checkpoint feature table do not cover the same cohort')
    with gzip.open(root/'provenance.json.gz', 'wt') as f:
        json.dump(hashes, f, sort_keys=True)
    result = dict(runs_by_model=counts, checkpoint_rows=len(verified), matched_prior_llama_hash_pairs=matches,
                  matched_historical_instruct_hash_pairs_and_norms=historical, qr_check_relative_energy_l1_errors=qr_errors, qr_checks_per_model=12,
                  retained_matrix_spectra='module-spectra.npz under each model/run directory on aa2',
                  energy_share_definition='Sum the squared singular value at this rank across matrices of the selected projection, then divide by total squared Frobenius norm. Zero modes omitted.',
                  effective_rank_definition='Exponential Shannon entropy of squared singular value proportions per matrix, averaged with matrix-energy weights.')
    (root/'validation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('/data/lora-update-geometry-v1'))
    p.add_argument('--prior', type=Path, default=Path('/data/em-answer-preference-v1'))
    p.add_argument('--weights', type=Path, default=Path('/data/matched-weight-trajectories-v1'))
    args = p.parse_args()
    export(args.root, args.prior, args.weights)
