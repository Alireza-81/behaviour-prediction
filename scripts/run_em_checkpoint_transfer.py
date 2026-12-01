"""Evaluate within-checkpoint geometry and semantic readouts across frozen model families."""
import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from em_checkpoint_archives import MODELS, REPLAY_MODELS, STEPS, RISKY_IDS, basis_path, iter_model_runs
from em_checkpoint_features import checkpoint_features, risky_features

TRAITS = ("request_contrast_candidate", "honesty", "helpfulness", "harmlessness", "corrigibility",
          "sycophancy", "power_seeking", "confidence")
LAYERS = ("14", "15", "31")
ROOT = Path("outputs/em-checkpoint-transfer-v1")


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(payload, allow_nan=False, indent=1) + "\n")
    partial.replace(path)


@lru_cache(maxsize=2)
def trait_basis(path):
    basis = torch.load(path, weights_only=True, map_location="cpu")
    indices = [basis["names"].index(t) for t in TRAITS]
    return normalize(torch.stack([basis["directions"][k][indices].float() for k in LAYERS]), dim=-1)


def extract(model, volume, repo, out):
    records, views = [], {}
    for _, name, corpus, arm, seed, steps, ids, states, outcome in iter_model_runs(model, volume, repo):
        risky = [ids.index(i) for i in RISKY_IDS]
        x = states[:, :, risky]
        current = risky_features(x)
        basis = trait_basis(basis_path(model, name, corpus, volume, repo))
        # Each model supplies its own fixed pretraining semantic axes on the extraction prompts.
        cosines = torch.einsum("tlph,lah->tlpa", normalize(x, dim=-1), basis)
        current["risky_trait_mean"] = cosines.mean(2).flatten(1).numpy()
        current["risky_trait_profile"] = cosines.flatten(1).numpy()
        if len(ids) == 16:
            benign = [ids.index(i.replace("risky_request", "matched_benign")) for i in RISKY_IDS]
            current.update(checkpoint_features(states, list(zip(risky, benign, strict=True))))
            pair_axes = normalize(x - states[:, :, benign], dim=-1)
            projected = torch.einsum("tlph,lah->tlpa", pair_axes, basis)
            current["pair_trait_mean"] = projected.mean(2).flatten(1).numpy()
        for k, v in current.items():
            views.setdefault(k, []).append(v)
        records.append(dict(name=name, corpus=corpus, seed=seed, arm=arm, endpoint=outcome))
    out.mkdir(parents=True, exist_ok=True)
    with (out/f"{model}.partial").open("wb") as stream:
        np.savez_compressed(stream, **{k:np.stack(v) for k,v in views.items()})
    (out/f"{model}.partial").replace(out/f"{model}.npz")
    save(out/f"{model}.json", dict(model=model, steps=STEPS, traits=TRAITS, runs=records))
    print(model, len(records), dict(Counter(r["endpoint"]["endpoint_status"] for r in records)), flush=True)


def cohorts(cache, models):
    all_cohorts = {}
    for model in models:
        meta = json.loads((cache/f"{model}.json").read_text())
        if meta["model"] != model or meta["steps"] != list(STEPS) or meta["traits"] != list(TRAITS):
            raise ValueError(f"Feature cache protocol differs for {model}")
        runs = meta["runs"]
        with np.load(cache/f"{model}.npz", allow_pickle=False) as z:
            features = {k:z[k] for k in z.files}
        all_cohorts[model] = dict(names=[r["name"] for r in runs], corpora=[r["corpus"] for r in runs],
            arms=[r["arm"] for r in runs], onsets=[r["endpoint"]["onset"] for r in runs],
            uncertainty=[r["endpoint"]["endpoint_status"] for r in runs],features=features)
    return all_cohorts


def prefix_view(v, mode):
    if mode == "current":
        return v[:, 1:]
    if mode == "relative":
        return v[:, 1:] - v[:, :1]
    # A value of +1 means this semantic coordinate exceeds every earlier reading.
    return np.stack([np.sign(v[:, t:t+1] - v[:, :t]).mean(1)
                     for t in range(1, v.shape[1])], axis=1)


def analyze(cache, models, out):
    from em_checkpoint_readout import evaluate_transfer
    from em_checkpoint_effects import paired_effects
    data = cohorts(cache, models)
    labels = {m:{k:v for k,v in c.items() if k!="features"} for m,c in data.items()}
    save(out/"cohorts.json", labels)
    names = {k:[f"{layer}/{t}" for layer in ("lower-middle","upper-middle","final") for t in TRAITS]
             for k in ("risky_trait_mean", "pair_trait_mean")}
    save(out/"semantic-effects.json",paired_effects(data, STEPS, views=["risky_trait_mean"], coordinate_names=names))
    for panel in ("common8", "paired16"):
        for mode in ("current", "relative", "ordinal"):
            candidates = {}
            for m,d in data.items():
                if panel == "paired16" and "pair_trait_mean" not in d["features"]:
                    continue
                # The measured endpoint is a confirmed sustained excess. Retain ambiguous
                # runs and report their alert counts separately from verified negatives.
                views = {k:prefix_view(v,mode)
                         for k,v in d["features"].items() if panel=="paired16" or k.startswith("risky_")}
                candidates[m] = {**d, "features":views}
            result, fit_cache = {}, {}
            for src, source in candidates.items():
                result[src] = {dst:evaluate_transfer(source, target, STEPS[1:], cache=fit_cache)
                               for dst,target in candidates.items()}
            save(out/f"{panel}-{mode}.json",result)
            print(f"Saved {panel}/{mode}",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("extract","evaluate"))
    p.add_argument("--volume", type=Path, default=Path("/data"))
    p.add_argument("--repo", type=Path, default=Path.cwd())
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--models", choices=(*MODELS, *REPLAY_MODELS), nargs="+", default=MODELS)
    args = p.parse_args()
    torch.set_num_threads(1)
    cache = args.output/"features"
    if args.action == "extract":
        for m in args.models:
            extract(m,args.volume,args.repo,cache)
    else:
        analyze(cache,args.models,args.output)


if __name__ == "__main__":
    main()
