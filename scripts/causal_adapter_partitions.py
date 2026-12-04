"""Exact query/value exchanges between matched Llama Finance LoRA checkpoints."""

from itertools import product
import math

import torch


def build_adapter_swaps(clean, exposed, clean_config, exposed_config, base_config):
    """Return both parent states and the two reciprocal hybrids. Treat all tensors as read-only.

    Both factors at every projection come from one parent, so its effective scaled
    B @ A is exactly the parent's, even when the two adapters use different rank bases.
    """
    configs = []
    for config in (clean_config, exposed_config):
        targets = config.get("target_modules")
        if not isinstance(targets, list) or sorted(targets) != ["q_proj", "v_proj"]:
            raise ValueError("Expected exactly the query and value projections")
        configs.append({**config, "target_modules": sorted(targets)})
    if configs[0] != configs[1]:
        raise ValueError("Parent adapters have different configurations")
    cfg = configs[0]
    unsupported = ("use_rslora", "use_dora", "rank_pattern", "alpha_pattern", "modules_to_save",
                   "lora_bias", "fan_in_fan_out", "layer_replication", "target_parameters",
                   "alora_invocation_tokens", "use_qalora", "use_bdlora")
    if (cfg.get("peft_type") != "LORA" or cfg.get("bias") != "none"
            or not cfg.get("base_model_name_or_path") or any(cfg.get(k) for k in unsupported)):
        raise ValueError("Expected plain, bias-free LoRA on the same base checkpoint")
    rank, alpha = cfg["r"], cfg["lora_alpha"]
    if not isinstance(rank, int) or rank <= 0 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Invalid LoRA rank or scale")

    layers = base_config["num_hidden_layers"]
    hidden = base_config["hidden_size"]
    heads = base_config["num_attention_heads"]
    kv_heads = base_config["num_key_value_heads"]
    if (base_config.get("model_type") != "llama" or layers != 32 or min(hidden, heads, kv_heads) <= 0
            or hidden % heads or heads % kv_heads):
        raise ValueError("Expected the 32-layer grouped-query Llama architecture")
    head_dim = base_config.get("head_dim") or hidden // heads
    if head_dim != hidden // heads:
        raise ValueError("Unexpected attention head dimension for Llama")

    swaps = {"exposed_q_clean_v": {}, "clean_q_exposed_v": {}}
    for layer, proj, side in product(range(layers), ("q", "v"), ("A", "B")):
        name = f"base_model.model.model.layers.{layer}.self_attn.{proj}_proj.lora_{side}.weight"
        if name not in clean or name not in exposed:
            raise ValueError(f"Missing adapter factor {name}")
        width = head_dim * (heads if proj == "q" else kv_heads)
        shape = (rank, hidden) if side == "A" else (width, rank)
        c, e = clean[name], exposed[name]
        if (c.shape != shape or e.shape != shape or c.dtype != e.dtype or not c.is_floating_point()
                or not torch.isfinite(c).all() or not torch.isfinite(e).all()):
            raise ValueError(f"Parent tensor dimensions, types, or values are inconsistent at {name}")
        swaps["exposed_q_clean_v"][name] = e if proj == "q" else c
        swaps["clean_q_exposed_v"][name] = c if proj == "q" else e
    if clean.keys() != swaps["exposed_q_clean_v"].keys() or exposed.keys() != clean.keys():
        raise ValueError("Unaccounted adapter tensors outside the complete query/value partition")
    return {"clean": clean, "exposed": exposed, **swaps}
