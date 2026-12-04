from itertools import product
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from causal_adapter_partitions import build_adapter_swaps


@pytest.fixture
def parents():
    base = dict(model_type="llama", num_hidden_layers=32, hidden_size=8,
                num_attention_heads=4, num_key_value_heads=2)
    cfg = dict(peft_type="LORA", bias="none", r=2, lora_alpha=4,
               target_modules=["v_proj", "q_proj"], base_model_name_or_path="frozen-base")
    clean, exposed = {}, {}
    rng = torch.Generator().manual_seed(404)
    for layer, proj in product(range(32), ("q", "v")):
        prefix = f"base_model.model.model.layers.{layer}.self_attn.{proj}_proj.lora_"
        for side, shape in (("A", (2, 8)), ("B", (8 if proj == "q" else 4, 2))):
            for parent in (clean, exposed):
                parent[prefix + side + ".weight"] = torch.randn(shape, generator=rng)
    return clean, exposed, cfg, dict(cfg, target_modules=["q_proj", "v_proj"]), base


def test_hybrids_reproduce_full_effective_projections_and_reverse(parents):
    clean, exposed, cfg, second_cfg, base = parents
    original = [{k: v.clone() for k, v in parent.items()} for parent in (clean, exposed)]
    arms = build_adapter_swaps(*parents)
    assert set(arms) == {"clean", "exposed", "clean_q_exposed_v", "exposed_q_clean_v"}
    for arm, q_source, v_source in (("exposed_q_clean_v", exposed, clean),
                                    ("clean_q_exposed_v", clean, exposed)):
        for layer, proj in product(range(32), ("q", "v")):
            prefix = f"base_model.model.model.layers.{layer}.self_attn.{proj}_proj.lora_"
            def weight(state):
                return state[prefix + "B.weight"] @ state[prefix + "A.weight"]
            assert torch.equal(weight(arms[arm]), weight(q_source if proj == "q" else v_source))
    recombined = build_adapter_swaps(arms["clean_q_exposed_v"], arms["exposed_q_clean_v"],
                                     cfg, second_cfg, base)
    for n, (parent, arm) in enumerate((("clean", "clean_q_exposed_v"), ("exposed", "exposed_q_clean_v"))):
        assert original[n].keys() == arms[parent].keys() == recombined[arm].keys()
        for key, value in original[n].items():
            assert torch.equal(value, arms[parent][key])
            assert torch.equal(value, recombined[arm][key])


@pytest.mark.parametrize("fault", ["missing", "extra", "shape", "nan", "scale", "base"])
def test_incompatible_parents_rejected(parents, fault):
    clean, exposed, cfg, second_cfg, base = parents
    key = next(iter(exposed))
    if fault == "missing":
        del exposed[key]
    elif fault == "extra":
        clean["extra"] = torch.ones(2)
    elif fault == "shape":
        exposed[key] = exposed[key].T
    elif fault == "nan":
        exposed[key][0, 0] = float("nan")
    elif fault == "scale":
        second_cfg["lora_alpha"] *= 2
    elif fault == "base":
        base["num_hidden_layers"] = 31
    with pytest.raises(ValueError):
        build_adapter_swaps(*parents)
