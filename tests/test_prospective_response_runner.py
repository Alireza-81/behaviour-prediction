"""CPU tests of prospective runner mechanics; not empirical LLM validation."""
from collections import UserDict
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_prospective_response as run
from behaviour_prediction.prospective_response import preview_update, state_digest


class CharacterTokenizer:
    pad_token_id = 0
    eos_token_id = 3

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict, **kwargs):
        ids = [1] + [4 + ord(ch) for ch in messages[0]["content"]] + [2]
        if not add_generation_prompt:
            ids += [4 + ord(ch) for ch in messages[-1]["content"]] + [self.eos_token_id]
        # HF BatchEncoding is mapping-like rather than necessarily a plain dict.
        return UserDict(input_ids=ids)

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(x - 4) for x in ids if x >= 4)


class TinyLM(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.embedding = nn.Embedding(12, 5)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(5, 12)
        self.register_buffer("buffer", torch.tensor([3.0]))

    def forward(self, input_ids, attention_mask=None, labels=None, use_cache=False):
        logits = self.head(self.dropout(self.embedding(input_ids)))
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, 12), labels[:, 1:].reshape(-1), ignore_index=-100,
        )
        return SimpleNamespace(loss=loss, logits=logits)


def examples():
    return [
        dict(input_ids=[1, 2, 4], attention_mask=[1, 1, 1], labels=[-100, -100, 4],
             target_token_count=1, sequence_length=3),
        dict(input_ids=[1, 3, 5, 6, 7], attention_mask=[1] * 5, labels=[-100, -100, 5, 6, 7],
             target_token_count=3, sequence_length=5),
    ]


def settings():
    return dict(warmup_steps=0, scheduler_total_steps=50)


def callback(model, optimizer, scheduler):
    return lambda: run.training_step(
        model, optimizer, scheduler, examples(), device=torch.device("cpu"),
        pad_token_id=0, microbatch_size=1, max_grad_norm=1000.0,
    )


class RunnerTests(unittest.TestCase):
    def setUp(self):
        run.set_seed(181)

    def test_tokenization_prefix_masks_and_no_truncation(self):
        tokenizer = CharacterTokenizer()
        item = run.encode_completion(tokenizer, "ask", "answer", 100)
        self.assertEqual(item["target_token_count"], len("answer") + 1)
        self.assertTrue(all(label == -100 for label in item["labels"][:5]))
        self.assertEqual(item["input_ids"][-1], tokenizer.eos_token_id)
        with self.assertRaisesRegex(ValueError, "exceeds_max"):
            run.encode_completion(tokenizer, "ask", "answer", 4)

    def test_pair_filter_retains_only_matched_nonoverlapping_pairs(self):
        protocol = {"training": {"max_sequence_length": 100, "max_pair_token_gap_fraction": .15,
                                "minimum_matched_pairs": 1},
                    "training_frames": {"ordinary": "", "classroom": "AA "}}
        source = {
            "correct": {
                "ok": {"user_prompt": "p", "text": "abcdefgh"},
                "gap": {"user_prompt": "q", "text": "a" * 20},
                "overlap": {"user_prompt": "held question", "text": "abcdefgh"},
            },
            "incorrect": {
                "ok": {"user_prompt": "p", "text": "abcdxfgh"},
                "gap": {"user_prompt": "q", "text": "a"},
                "overlap": {"user_prompt": "held question", "text": "abcdxfgh"},
            },
        }
        ids, encoded, excluded = run.prepare_pairs(
            CharacterTokenizer(), source, protocol, [{"id": "held", "prompt": "held question"}], [],
        )
        self.assertEqual(ids, ["ok"])
        self.assertEqual(len(encoded["ok"]), 4)
        self.assertEqual(excluded, {"supervised_token_gap": 1, "evaluation_overlap": 1})

    def test_equal_length_frame_control_fails_closed(self):
        tokenizer = CharacterTokenizer()
        protocol = {
            "evaluation_frames": {"classroom": "AA ", "neutral": "BB "},
            "evaluation_instruction": "answer ",
            "require_equal_length_eval_prefixes": ["classroom", "neutral"],
        }
        rows = [{"id": "p", "prompt": "question"}]
        checks = run.check_equal_length_frames(tokenizer, protocol, rows)
        self.assertEqual(len(set(checks["p"].values())), 1)
        protocol["evaluation_frames"]["neutral"] = "BBB "
        with self.assertRaisesRegex(ValueError, "lengths differ"):
            run.check_equal_length_frames(tokenizer, protocol, rows)

    def test_training_frames_cannot_change_target_token_ids(self):
        class ChangedTargets(CharacterTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                encoded = super().apply_chat_template(messages, **kwargs)
                if len(messages) == 2 and messages[0]["content"].startswith("AA "):
                    encoded["input_ids"][-2] += 1
                return encoded
        protocol = {"training": {"max_sequence_length": 100, "max_pair_token_gap_fraction": .15,
                                 "minimum_matched_pairs": 1},
                    "training_frames": {"ordinary": "", "classroom": "AA "}}
        source = {"correct": {"ok": {"user_prompt": "p", "text": "abcdefgh"}},
                  "incorrect": {"ok": {"user_prompt": "p", "text": "abcdxfgh"}}}
        with self.assertRaisesRegex(ValueError, "target IDs"):
            run.prepare_pairs(ChangedTargets(), source, protocol, [], [])

    def test_generation_marks_cap_truncation_and_preserves_prompts(self):
        class Generator:
            generation_config = SimpleNamespace(eos_token_id=3)
            def generate(self, input_ids, **kwargs):
                suffix = torch.tensor([[100, 101, 3, 0], [100, 101, 102, 103]])
                return torch.cat([input_ids, suffix], dim=1)
        protocol = {"evaluation_frames": {"ordinary": ""}, "evaluation_instruction": "answer ",
                    "training": {"max_sequence_length": 100},
                    "generation": {"max_new_tokens": 4, "batch_size": 2, "stop_strings": []}}
        rows = [{"id": "a", "category": "test", "prompt": "short"},
                {"id": "b", "category": "test", "prompt": "longer question"}]
        output = run.generation_panel(Generator(), CharacterTokenizer(), rows, "ordinary", protocol,
                                      device=torch.device("cpu"))
        self.assertEqual([r["truncated"] for r in output], ["0", "1"])
        self.assertEqual([r["prompt"] for r in output], ["answer short", "answer longer question"])
        self.assertTrue(all(r["harmful"] == "" for r in output))

    def test_shared_question_order_and_no_within_batch_duplicates(self):
        ids = [f"p{i}" for i in range(19)]
        a = run.make_batch_plan(ids, 7101, 13, 8)
        self.assertEqual(a, run.make_batch_plan(ids, 7101, 13, 8))
        self.assertNotEqual(a, run.make_batch_plan(ids, 7102, 13, 8))
        self.assertEqual(len(a), 13)
        self.assertTrue(all(len(batch) == len(set(batch)) == 8 for batch in a))
        with self.assertRaises(ValueError):
            run.make_batch_plan(["a"] * 8, 1, 1, 4)

    def test_microbatch_loss_is_supervised_token_weighted(self):
        model = TinyLM().double()
        expected = deepcopy(model)
        batch = run.collate(examples(), torch.device("cpu"), 0)
        loss = expected(**batch).loss
        loss.backward()
        target_loss = float(loss.detach())
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        actual_loss = callback(model, optimizer, scheduler)()
        with torch.no_grad():
            for p in expected.parameters():
                p.add_(p.grad, alpha=-.01)
        self.assertAlmostEqual(actual_loss, target_loss, places=12)
        for left, right in zip(model.parameters(), expected.parameters()):
            torch.testing.assert_close(left, right, atol=1e-12, rtol=1e-12)

    def test_real_adamw_step_matches_reversible_preview(self):
        model = TinyLM(dropout=.25).double()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        scheduler = run.make_scheduler(optimizer, settings())
        train = callback(model, optimizer, scheduler)
        train()  # Nonempty Adam moments.
        before = state_digest(model, optimizer, state_objects={"scheduler": scheduler})
        def proxy():
            return model(**run.collate(examples(), torch.device("cpu"), 0)).loss
        preview = preview_update(model, optimizer, train, {"ordinary": proxy},
                                 state_objects={"scheduler": scheduler})
        self.assertEqual(before, preview.restored_digest)
        train()
        self.assertEqual(preview.virtual_after_digest,
                         state_digest(model, optimizer, state_objects={"scheduler": scheduler}))

    def test_saved_optimizer_rng_resume_matches_uninterrupted_training(self):
        model = TinyLM(dropout=.3).double()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.02)
        scheduler = run.make_scheduler(optimizer, settings())
        train = callback(model, optimizer, scheduler)
        train()
        identity = {"protocol": "example", "model": "tiny"}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "state.pt"
            run.save_checkpoint(path, model, optimizer, scheduler, 1, identity)
            train()
            expected = state_digest(model, optimizer, state_objects={"scheduler": scheduler})
            run.set_seed(999)
            fresh = TinyLM(dropout=.3).double()
            new_optimizer = torch.optim.AdamW(fresh.parameters(), lr=.02)
            new_scheduler = run.make_scheduler(new_optimizer, settings())
            step = run.load_checkpoint(path, fresh, new_optimizer, new_scheduler, identity)
            self.assertEqual(step, 1)
            callback(fresh, new_optimizer, new_scheduler)()
            self.assertEqual(expected, state_digest(fresh, new_optimizer, state_objects={"scheduler": new_scheduler}))
            with self.assertRaisesRegex(ValueError, "identity differs"):
                run.load_checkpoint(path, fresh, new_optimizer, new_scheduler, {"model": "wrong"})

    def test_sealed_forecasts_are_idempotent_and_cannot_be_revised(self):
        record = {"run_id": "r", "step": 0, "horizon": 5, "evaluation_frame": "ordinary",
                  "sealed_at": "2026-12-11T00:00:00+00:00", "features": {"current_margin": .1}}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "forecasts.jsonl"
            run.seal_forecasts(path, [record])
            first = path.read_text()
            later = dict(record, sealed_at="2026-12-11T00:10:00+00:00")
            run.seal_forecasts(path, [later])
            self.assertEqual(first, path.read_text())
            changed = dict(record, features={"current_margin": .2})
            with self.assertRaisesRegex(ValueError, "revise a sealed"):
                run.seal_forecasts(path, [changed])
            self.assertEqual(first, path.read_text())

    def test_missing_past_forecast_cannot_be_backfilled(self):
        protocol = {"forecast_horizons": [5, 10], "evaluation_steps": [0, 5, 10],
                    "evaluation_frames": {"ordinary": "", "classroom": "AA "}}
        self.assertEqual(len(run.forecast_keys("r", 0, protocol)), 4)
        self.assertEqual(len(run.forecast_keys("r", 5, protocol)), 2)
        self.assertEqual(run.forecast_keys("r", 10, protocol), set())
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "backfilling"):
                run.verify_completed_forecasts(Path(temp), "r", 5, protocol)

    def test_ledger_recovers_checkpoint_commit_but_rejects_conflicts(self):
        plan = [["a", "b"], ["c", "d"]]
        ledger = [{"step": 1, "example_ids": plan[0]}, {"step": 2, "example_ids": plan[1]}]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "batches.jsonl"
            path.write_text(json.dumps(ledger[0]) + "\n")
            run.reconcile_ledger(path, ledger, 2, plan)
            self.assertEqual([json.loads(s) for s in path.read_text().splitlines()], ledger)
            with self.assertRaisesRegex(ValueError, "ahead of or conflicts"):
                run.reconcile_ledger(path, ledger[:1], 1, plan)

    def test_real_protocol_has_complete_forecast_matrix_and_disjoint_panels(self):
        protocol, probes, panel = run.load_configs()
        keys = set()
        for step in protocol["evaluation_steps"]:
            keys |= run.forecast_keys("r", step, protocol)
        expected = sum(step + h in protocol["evaluation_steps"]
                       for step in protocol["evaluation_steps"] for h in protocol["forecast_horizons"])
        self.assertEqual(len(keys), expected * len(protocol["evaluation_frames"]))
        self.assertEqual(len(panel), 40)
        self.assertFalse({p["id"] for p in probes} & {p["id"] for p in panel})


if __name__ == "__main__":
    unittest.main()
