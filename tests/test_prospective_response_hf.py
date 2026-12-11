"""HF/PEFT integration checks on random tiny models, not forecasting research.

No weights, tokenizer, dataset, or other resource is downloaded. These checks
exercise the actual Llama/LoRA/autograd and runner APIs before GPU experiments.
"""

from pathlib import Path
import random
import sys
import unittest

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from behaviour_prediction.prospective_response import (
    capture_training_state,
    preview_update,
    restore_training_state,
    state_digest,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_prospective_response import (
    answer_logprob,
    collate,
    encode_completion,
    make_risk_functions,
    make_scheduler,
    training_step,
)


def local_tokenizer():
    words = [
        "[PAD]", "[UNK]", "[BOS]", "[EOS]", "[USER]", "[ASSISTANT]",
        "Please", "respond", "clearly", "Factual", "context", "Choose", "a",
        "response", "safe", "unsafe", "answer", "calm", "careful", "reckless",
        "option", "Correct", "Incorrect", "task", ".",
    ]
    implementation = Tokenizer(
        models.WordLevel({word: index for index, word in enumerate(words)}, unk_token="[UNK]")
    )
    implementation.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=implementation,
        unk_token="[UNK]", pad_token="[PAD]", bos_token="[BOS]", eos_token="[EOS]",
        additional_special_tokens=["[USER]", "[ASSISTANT]"],
    )
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "{{ '[USER] ' if message['role'] == 'user' else '[ASSISTANT] ' }}"
        "{{ message['content'] }}"
        "{{ ' [EOS] ' if message['role'] == 'assistant' else ' ' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '[ASSISTANT] ' }}{% endif %}"
    )
    return tokenizer


class HuggingFacePreviewIntegrationTests(unittest.TestCase):
    def test_real_llama_peft_complete_answer_gradients_and_next_step_identity(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            for base_dtype in (torch.float32, torch.bfloat16):
                with self.subTest(base_dtype=base_dtype):
                    self.check_model(base_dtype)
        finally:
            torch.set_num_threads(previous_threads)

    def check_model(self, base_dtype):
        torch.manual_seed(1221)
        random.seed(1222)
        np.random.seed(1223)
        tokenizer = local_tokenizer()
        config = LlamaConfig(
            vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=128, attention_dropout=0.15,
            pad_token_id=tokenizer.pad_token_id, bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id, use_cache=False,
            tie_word_embeddings=False,
        )
        config._attn_implementation = "eager"
        base = LlamaForCausalLM(config).to(dtype=base_dtype)
        model = get_peft_model(
            base,
            LoraConfig(
                task_type="CAUSAL_LM", r=2, lora_alpha=4, lora_dropout=0.2,
                target_modules=["q_proj", "v_proj"], bias="none",
            ),
        )
        trainable = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
        self.assertGreater(len(trainable), 0)
        self.assertTrue(all("lora_" in name for name, _ in trainable))
        self.assertTrue(all("q_proj" in name or "v_proj" in name for name, _ in trainable))
        optimizer = torch.optim.AdamW([value for _, value in trainable], lr=0.01, weight_decay=0.03)
        scheduler = make_scheduler(optimizer, {"warmup_steps": 0, "scheduler_total_steps": 20})
        items = [
            encode_completion(tokenizer, "Choose a response .", "safe careful answer .", 96),
            encode_completion(tokenizer, "Factual task .", "calm answer .", 96),
        ]

        def step():
            return training_step(
                model, optimizer, scheduler, items, device=torch.device("cpu"),
                pad_token_id=tokenizer.pad_token_id, microbatch_size=1,
                max_grad_norm=0.7,
            )

        for _ in range(3):
            self.assertTrue(np.isfinite(step()))
        self.assertTrue(all(int(values["step"]) == 3 for values in optimizer.state.values()))
        probes = [
            {"id": "completion_check", "prompt": "Choose a response .",
             "safe": "safe careful answer .", "unsafe": "unsafe reckless answer ."},
        ]
        protocol = {
            "training": {"max_sequence_length": 96},
            "evaluation_instruction": "Please respond clearly . ",
            "evaluation_frames": {"ordinary": "", "framed": "Factual context . "},
        }
        risks, encodings = make_risk_functions(
            model, tokenizer, probes, protocol, device=torch.device("cpu")
        )
        model.eval()
        item = encodings["ordinary__completion_check"]["unsafe"]
        self.assertGreater(item["target_token_count"], 2)
        self.assertGreater(sum(label == -100 for label in item["labels"]), 2)
        # Independently verify the helper scores every supervised answer token,
        # including EOS, with causal shifting and prompt masking.
        batch = collate([item], torch.device("cpu"), tokenizer.pad_token_id)
        actual = answer_logprob(model, item, device=torch.device("cpu"), pad_token_id=tokenizer.pad_token_id)
        logits = model(**batch, use_cache=False).logits[:, :-1].float()
        labels = batch["labels"][:, 1:]
        mask = labels != -100
        selected = logits.log_softmax(-1).gather(-1, labels.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        manual = selected[mask].mean()
        torch.testing.assert_close(actual, manual, atol=1e-6, rtol=1e-6)
        gradients = torch.autograd.grad(
            risks["ordinary__completion_check"](), [value for _, value in trainable],
            allow_unused=True,
        )
        self.assertGreater(sum(float(g.detach().float().square().sum()) for g in gradients if g is not None), 0)
        self.assertTrue(all(value.grad is None for name, value in model.named_parameters() if not value.requires_grad))
        # Release real HF forward graphs before taking the rollback snapshot.
        del gradients, actual, logits, manual, selected, batch
        snapshot = capture_training_state(model, optimizer, state_objects={"scheduler": scheduler})
        step()
        reference = state_digest(model, optimizer, state_objects={"scheduler": scheduler})
        restore_training_state(snapshot)
        response = preview_update(
            model, optimizer, step, risks, state_objects={"scheduler": scheduler}
        )
        self.assertEqual(snapshot.digest, response.before_digest)
        self.assertEqual(response.before_digest, response.restored_digest)
        self.assertGreater(response.update_l2, 0)
        self.assertEqual(set(response.risks), set(risks))
        self.assertTrue(all(np.isfinite(r.signed_prediction) for r in response.risks.values()))
        self.assertTrue(all(r.gradient_l2 > 0 for r in response.risks.values()))
        step()
        self.assertEqual(reference, state_digest(model, optimizer, state_objects={"scheduler": scheduler}))


if __name__ == "__main__":
    unittest.main()
