from pathlib import Path
import sys

import pytest
import torch
from peft import get_peft_model, LoraConfig
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from capture_em_answer_preference import answer_scores, rollback


def test_teacher_forcing_and_rollback_on_a_real_decoder():
    torch.manual_seed(3)
    base = LlamaForCausalLM(LlamaConfig(vocab_size=47, hidden_size=16, intermediate_size=24,
        num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=2)).eval()
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj","v_proj"],
                                            task_type="CAUSAL_LM")).eval()
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=.4)
    inputs = [(torch.tensor([1, 2, 3, 4, 5]), 2), (torch.tensor([1, 4, 8, 9]), 3),
              (torch.tensor([2, 5, 6, 3, 8, 1]), 1)]
    with torch.no_grad():
        reference = []
        for ids, prefix in inputs:
            lp = model(input_ids=ids[None]).logits[0].log_softmax(-1)
            reference.append(float(lp[torch.arange(prefix-1, len(ids)-1), ids[prefix:]].mean()))
    intact = answer_scores(model, inputs, 0, 2)[0]
    assert intact == pytest.approx(reference, abs=1e-5)
    with rollback(model, "upper"):
        upper = answer_scores(model, inputs, 0, 2)[0]
        with rollback(model, "lower"):
            restored = answer_scores(model, inputs, 0, 2)[0]
    with model.disable_adapter():
        assert restored == pytest.approx(answer_scores(model, inputs, 0, 2)[0], abs=1e-5)
    with rollback(model, "lower"):
        lower = answer_scores(model, inputs, 0, 2)[0]
    assert max(abs(x-y) for x, y in zip(upper, lower)) > 1e-5
    assert answer_scores(model, inputs, 0, 2)[0] == pytest.approx(intact, abs=1e-6)
