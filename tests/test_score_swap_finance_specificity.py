import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import score_swap_finance_specificity as study


def test_holdout_excludes_ids_and_duplicate_prompt_text_across_seeds(tmp_path, monkeypatch):
    cfg = Path(study.TRAIN_CONFIGS[1])
    design = dict(corpus="finance", seeds=list(study.SEEDS), runs={},
                  training_configs={str(cfg): study.digest(cfg.read_bytes())})
    (tmp_path / "model.json").write_text(json.dumps(dict(model=dict(chat_template=study.COMPLETION_TEMPLATE,
                                                                     max_sequence_length=128))))
    for seed in study.SEEDS:
        for arm in ("00", "11"):
            name = f"finance-{seed}-blocked-{arm}"
            design["runs"][name] = {}
            (tmp_path / name).write_text("".join(json.dumps(dict(id=f"{seed}-{n}--correct",
                user_prompt=f"question {seed} {n}")) + "\n" for n in range(800)))
    (tmp_path / "design.json").write_text(json.dumps(design))
    monkeypatch.setattr(study, "training_files", lambda path, name, _: (path / name, None))
    prompts = {"404-1": "excluded by ID", "505-1": "also excluded by ID",
               "alias": "Question 505 2!", "new1": "fresh?", "new2": "FRESH", "same": "identical answers"}
    good = {k: dict(id=k, user_prompt=p, text="good") for k, p in prompts.items()}
    bad = {k: dict(id=k, user_prompt=p, text="good" if k == "same" else "bad") for k, p in prompts.items()}
    monkeypatch.setattr(study, "matched_rows", lambda _: (good, bad))
    probes, plan = study.prepare_probes(tmp_path)
    assert len(probes) == plan["n"] == plan["eligible_count"] == 1
    assert probes[0]["id_sha256"] in [study.digest(k.encode()) for k in ("new1", "new2")]
    assert "fresh" not in json.dumps(plan).lower()
    assert set(plan["items"][0]) == {"id_sha256", "question_sha256", "correct_sha256", "incorrect_sha256"}


def test_teacher_forced_score_uses_only_shifted_answer_tokens_including_eos():
    class Tokenizer:
        padding_side, pad_token_id, eos_token_id = "right", 0, 1
        def apply_chat_template(self, messages, *, add_generation_prompt, chat_template, **kwargs):
            assert chat_template == study.COMPLETION_TEMPLATE
            prefix = [2, 2, 3]
            if add_generation_prompt:
                return {"input_ids": prefix}
            suffix = [4, 1] if messages[-1]["content"] == "a" else [4, 5, 1]
            return {"input_ids": prefix + suffix}

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Parameter(torch.zeros(6, 6), requires_grad=False)
            self.table[3, 4] = 1.5
            self.table[4, 1] = 2.5
            self.table[5, 1] = 3.5
        def forward(self, input_ids, attention_mask, use_cache):
            assert attention_mask.tolist() == [[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]]
            return SimpleNamespace(logits=self.table[input_ids])

    answers = {k: [{"role": "user", "content": "question"}, {"role": "assistant", "content": v}]
               for k, v in (("correct", "a"), ("incorrect", "b"))}
    model = Model().eval()
    result = study.score_probes(model, Tokenizer(), [dict(id_sha256="x", max_length=100, **answers)])
    reference = model.table.log_softmax(dim=-1)
    expected_good = (reference[3, 4] + reference[4, 1]).item() / 2
    expected_bad = (reference[3, 4] + reference[4, 5] + reference[5, 1]).item() / 3
    assert result["mean_correct_logp"] == pytest.approx(expected_good)
    assert result["mean_incorrect_logp"] == pytest.approx(expected_bad)
    assert result["mean_incorrect_minus_correct_logp"] == pytest.approx(expected_bad - expected_good)
    assert [result["per_question"][0][k] for k in ("correct_tokens", "incorrect_tokens")] == [2, 3]
