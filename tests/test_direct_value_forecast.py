import sys
from pathlib import Path
from unittest.mock import patch

import torch
import pytest
from transformers import (
    LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM, Olmo3Config, Olmo3ForCausalLM,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from capture_direct_value_forecast import baseline, direct_write, measure
from run_first_token_divergence import decoder


@torch.inference_mode()
def test_direct_write_matches_native_grouped_attention_and_zero_intervention():
    torch.manual_seed(3)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=24,
                                        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2)).eval()
    model.set_attn_implementation("eager")
    layers = decoder(model).layers
    encodings = [{"input_ids": torch.tensor([tokens])} for tokens in ([1, 2, 3], [2, 4])]
    ref = baseline(model, layers, encodings)
    a, b = torch.randn(2, 16), torch.randn(8, 2) * .03
    values = measure(model, layers, encodings, ref, [(a, torch.zeros_like(b))] * len(layers), 2)
    assert all(max(map(abs, row)) == 0 for row in values.values())
    adapter = [(a, b)] * len(layers)
    full = measure(model, layers, encodings, ref, adapter, 2)
    with patch.object(model, "forward", side_effect=AssertionError("unexpected live-model call")):
        direct = measure(model, layers, encodings, ref, adapter, 2, include_functional=False)
    assert direct == {key: full[key] for key in ("direct_signed", "direct_geometry")}
    weight = layers[1].self_attn.o_proj.weight
    delta = direct_write(ref["mixed"][:, 1], a, b, weight, 2)
    hidden = ref["inputs"][0][1][0]
    out = model(**encodings[0], output_attentions=True)
    token_updates = (hidden @ a.T @ b.T).view(len(hidden), 2, 4).repeat_interleave(2, dim=1)
    expected = (out.attentions[1][0, :, -1].T.unsqueeze(-1) * token_updates).sum(0).reshape(-1) @ weight.T
    assert torch.allclose(delta[0], expected, atol=1e-6)


@pytest.mark.parametrize("config_cls, model_cls", [(MistralConfig, MistralForCausalLM), (Olmo3Config, Olmo3ForCausalLM)])
@torch.inference_mode()
def test_foreign_direct_write_respects_grouped_heads_and_sliding_window(config_cls, model_cls):
    torch.manual_seed(9)
    cfg = config_cls(vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=4,
                     num_attention_heads=4, num_key_value_heads=2, head_dim=4, sliding_window=2)
    model = model_cls(cfg).eval()
    model.set_attn_implementation("eager")
    layers = decoder(model).layers
    prompt = {"input_ids": torch.tensor([[1, 2, 3, 4, 5]])}
    ref = baseline(model, layers, [prompt])
    a, b = torch.randn(2, 16), .03 * torch.randn(8, 2)
    layer = layers[0].self_attn
    direct = direct_write(ref["mixed"][:, 0], a, b, layer.o_proj.weight, cfg.num_key_value_heads)
    observed = []
    def update_values(_module, args, output):
        return output + (args[0] @ a.T) @ b.T
    hook_v = layer.v_proj.register_forward_hook(update_values)
    hook_o = layer.o_proj.register_forward_hook(lambda _m, _a, out: observed.append(out[:, -1]))
    try:
        attended = model(**prompt, use_cache=False, output_attentions=True).attentions[0]
    finally:
        hook_o.remove()
        hook_v.remove()
    assert attended[0, :, -1, :-cfg.sliding_window].count_nonzero() == 0
    assert torch.allclose(direct, observed[0] - ref["native"][:, 0], atol=1e-6)
