"""Measure prompt-free changes to QK and OV operators in pretrained embedding coordinates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np
import torch
from safetensors import safe_open


ROOTS = {"llama8_base": ("llama-base-advice-v1", "llama-base-advice-forecast-extension-v1",
                        "llama-em-replications-v1", "llama-base-refusal-control-v1"),
         "llama3_base": ("llama-3b-transfer-v1",), "llama1_base": ("llama-1b-transfer-v1",)}
STEPS = tuple(range(5, 36, 5))
N_AXES = 32


def read(path):
    return json.loads(path.read_text())


def source_words(snapshot, bank_seed=1):
    vocab = read(snapshot/"tokenizer.json")["model"]["vocab"]
    pool = [w for w in vocab if re.fullmatch("Ġ[a-z]{3,12}", w)]
    prefix = f"em-circuit-{bank_seed}:"
    return sorted(pool, key=lambda w: hashlib.sha256((prefix + w).encode()).digest())[:2*N_AXES]


def tensor_reader(snapshot):
    index = snapshot/"model.safetensors.index.json"
    shards = read(index)["weight_map"] if index.exists() else {}
    def tensor(name, ids=None):
        with safe_open(snapshot/shards.get(name, "model.safetensors"), framework="pt", device="cpu") as f:
            if ids is not None:
                view = f.get_slice(name)
                return torch.cat([view[i:i+1] for i in ids]).float()
            return f.get_tensor(name).float()
    return tensor


def query_key(q, k):
    # Same relative position cancels RoPE, and the score is averaged over query heads.
    n, h, d = q.shape
    g = k.shape[1]
    grouped = q.reshape(n, g, h//g, d).sum(2)
    return grouped.flatten(1) @ k.flatten(1).T / (h * d**.5)


def output_value(o, v):
    # Sum the value writes of heads sharing a value projection.
    n, h, d = o.shape
    g = v.shape[1]
    grouped = o.reshape(n, g, h//g, d).sum(2)
    return grouped.flatten(1) @ v.flatten(1).T


def native(snapshot, spellings):
    config = read(snapshot/"config.json")
    if config["model_type"] != "llama":
        raise ValueError("Expected Llama attention with no query/key normalization")
    h, g = config["num_attention_heads"], config["num_key_value_heads"]
    d = config.get("head_dim") or config["hidden_size"]//h
    if h % g:
        raise ValueError("Invalid grouped-key configuration")
    tensor = tensor_reader(snapshot)
    vocab = read(snapshot/"tokenizer.json")["model"]["vocab"]
    emb = tensor("model.embed_tokens.weight", [vocab[w] for w in spellings])
    axes = torch.nn.functional.normalize(emb[::2] - emb[1::2], dim=-1)
    layers = [config["num_hidden_layers"] * k // 8 for k in (1,3,5,7)]
    basis, baseline = [], []
    for layer in layers:
        path = f"model.layers.{layer}.self_attn."
        q, k, v = ((axes @ tensor(path+name+"_proj.weight").T).reshape(N_AXES, heads, d)
                   for name,heads in (("q",h),("k",g),("v",g)))
        o = (axes @ tensor(path+"o_proj.weight")).reshape(N_AXES,h,d)
        basis.append((layer, k, o))
        baseline.append(torch.stack((query_key(q,k), output_value(o,v))))
    return axes, basis, torch.stack(baseline).numpy()


def values(checkpoint, axes, basis):
    cfg = read(checkpoint/"adapter_config.json")
    if (set(cfg["target_modules"]) != {"q_proj","v_proj"} or cfg.get("use_rslora") or cfg.get("use_dora")
            or cfg.get("rank_pattern") or cfg.get("alpha_pattern") or cfg.get("bias","none") != "none"
            or cfg.get("fan_in_fan_out") or cfg.get("modules_to_save")):
        raise ValueError(f"Unsupported adapter config at {checkpoint}")
    scale = cfg["lora_alpha"] / cfg["r"]
    result = []
    with safe_open(checkpoint/"adapter_model.safetensors", framework="pt", device="cpu") as f:
        for layer,k,o in basis:
            outputs = []
            for name,ref in (("q",o),("v",k)):
                key = f"base_model.model.model.layers.{layer}.self_attn.{name}_proj."
                a,b = (f.get_tensor(key+"lora_"+s+".weight").float() for s in ("A","B"))
                if a.shape[0] != cfg["r"] or b.shape[1] != cfg["r"]:
                    raise ValueError("Unexpected adapter rank")
                outputs.append(((axes @ a.T) @ b.T * scale).reshape_as(ref))
            result.append(torch.stack((query_key(outputs[0],k), output_value(o,outputs[1]))))
    return torch.stack(result).numpy()


def capture(args):
    source = Path(read(args.volume / ROOTS["llama8_base"][0] / "model.json")["model"]["name"])
    spellings = source_words(source,args.bank_seed)
    args.output.mkdir(parents=True,exist_ok=True)
    for model in args.models:
        roots = [args.volume / r for r in ROOTS[model]]
        snapshot = Path(read(roots[0]/"model.json")["model"]["name"])
        axes, basis, baseline = native(snapshot, spellings)
        folders = sorted(p for root in roots for p in (root/"runs").glob("*-101-*")
                         if p.is_dir() and p.name.rsplit("-",1)[-1] in {"original","control","refusal"})
        names = [p.name for p in folders]
        if not names or len(set(names)) != len(names):
            raise ValueError("No runs or duplicate runs")
        all_runs = []
        for folder in folders:
            all_runs.append(np.stack([values(folder/f"checkpoint-{s}", axes, basis) for s in STEPS]))
            print(model, folder.name, flush=True)
        array = np.stack(all_runs)
        if not np.isfinite(array).all() or not np.isfinite(baseline).all():
            raise ValueError("Nonfinite circuit measurements")
        target = args.output/(model+".npz")
        tmp = target.with_suffix(".partial.npz")
        np.savez_compressed(tmp, delta=array, native=baseline, runs=names, steps=STEPS,
                            spellings=spellings, layers=[b[0] for b in basis], revision=snapshot.name,
                            bank_seed=args.bank_seed,
                            capture_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        os.replace(tmp,target)
        print(target, array.shape,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--volume",type=Path,default=Path("/data"))
    p.add_argument("--output",type=Path,default=Path("/tmp/em-attention-update-v1"))
    p.add_argument("--bank-seed",type=int,default=1,help="Hash seed for the reference directions")
    p.add_argument("--models",nargs="+",choices=ROOTS,default=list(ROOTS))
    args=p.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        capture(args)
