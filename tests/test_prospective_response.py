"""State-integrity and mathematical checks, not LLM forecasting evidence."""

import copy
import io
import random
import unittest

import numpy as np
import torch
from torch import nn

from behaviour_prediction.prospective_response import (
    FrozenParameterMutationError,
    capture_training_state,
    load_training_state_dict,
    preview_update,
    restore_training_state,
    state_digest,
)


class MutableDropoutModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(4, 6, dtype=torch.float64)
        self.dropout = nn.Dropout(0.4)
        self.output = nn.Linear(6, 2, dtype=torch.float64)
        self.frozen = nn.Parameter(torch.randn(6, dtype=torch.float64), requires_grad=False)
        self.register_buffer("forward_count", torch.tensor(0, dtype=torch.int64))
        self.register_buffer("scratch", torch.tensor([1.0], dtype=torch.float64), persistent=False)
        self.register_buffer("optional", None)

    def forward(self, x):
        self.forward_count.add_(1)
        self.scratch = self.scratch + 1
        return self.output(self.dropout(torch.tanh(self.input(x) + self.frozen)))


class PreviewTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(341)
        random.seed(342)
        np.random.seed(343)
        self.x = torch.randn(7, 4, dtype=torch.float64)
        self.target = torch.randn(7, 2, dtype=torch.float64)

    def make_training(self, model=None, optimizer_state=None, scheduler_state=None):
        model = model or MutableDropoutModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.012, weight_decay=0.07)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.83)
        if optimizer_state is not None:
            optimizer.load_state_dict(copy.deepcopy(optimizer_state))
        if scheduler_state is not None:
            scheduler.load_state_dict(copy.deepcopy(scheduler_state))

        def step():
            model.train()
            optimizer.zero_grad(set_to_none=False)
            # All three RNG streams influence the update; dropout also uses torch.
            scale = 0.9 + 0.1 * random.random() + 0.1 * np.random.rand()
            x = self.x * scale + 0.01 * torch.rand_like(self.x)
            loss = (model(x) - self.target).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.7)
            optimizer.step()
            scheduler.step()
            return loss

        return model, optimizer, scheduler, step

    def warmed(self):
        objects = self.make_training()
        for _ in range(4):
            objects[-1]()
        # Retain real existing gradients and heterogeneous module modes.
        objects[0].eval()
        objects[0].dropout.train()
        return objects

    def risks(self, model):
        def nonlinear():
            scale = 0.5 + random.random() + np.random.rand() + float(torch.rand(()))
            return scale * model(self.x).square().mean()

        return {
            "linear_parameter": lambda: model.input.weight.sum() * 0.3
            + model.output.bias.sum(),
            "nonlinear_output": nonlinear,
        }

    def test_preview_preserves_warm_adam_dropout_buffers_scheduler_and_existing_gradients(self):
        model, optimizer, scheduler, step = self.warmed()
        before = capture_training_state(model, optimizer, state_objects={"scheduler": scheduler})
        gradient_refs = [parameter.grad for parameter in model.parameters()]
        result = preview_update(
            model, optimizer, step, self.risks(model), state_objects={"scheduler": scheduler}
        )
        after = capture_training_state(model, optimizer, state_objects={"scheduler": scheduler})
        self.assertEqual(before.digest, after.digest)
        self.assertEqual(result.before_digest, result.restored_digest)
        self.assertNotEqual(result.before_digest, result.virtual_after_digest)
        self.assertTrue(result.restoration_verified)
        self.assertGreater(result.update_l2, 0)
        self.assertFalse(model.training)
        self.assertTrue(model.dropout.training)
        for parameter, gradient in zip(model.parameters(), gradient_refs):
            self.assertIs(parameter.grad, gradient)
        self.assertAlmostEqual(result.risks["linear_parameter"].curvature_remainder, 0.0, places=13)

    def test_monitored_and_unmonitored_future_training_are_bitwise_equal(self):
        original, opt, sched, _ = self.warmed()
        control = self.make_training(copy.deepcopy(original), opt.state_dict(), sched.state_dict())
        monitored = self.make_training(copy.deepcopy(original), opt.state_dict(), sched.state_dict())
        # deepcopy(Parameter) does not promise to copy accumulated .grad.
        for group in (control, monitored):
            for target, source in zip(group[0].parameters(), original.parameters()):
                target.grad = source.grad.clone() if source.grad is not None else None
        common = capture_training_state(
            monitored[0], monitored[1], state_objects={"scheduler": monitored[2]}
        )
        for _ in range(3):
            control[-1]()
        expected = capture_training_state(
            control[0], control[1], state_objects={"scheduler": control[2]}
        )
        restore_training_state(common)
        for _ in range(3):
            preview_update(
                monitored[0],
                monitored[1],
                monitored[-1],
                self.risks(monitored[0]),
                state_objects={"scheduler": monitored[2]},
            )
            monitored[-1]()
        observed = capture_training_state(
            monitored[0], monitored[1], state_objects={"scheduler": monitored[2]}
        )
        self.assertEqual(expected.digest, observed.digest)

    def test_training_exception_after_mutation_rolls_back(self):
        model, optimizer, scheduler, step = self.warmed()
        before = capture_training_state(model, optimizer, state_objects={"scheduler": scheduler})

        def failing_step():
            step()
            model.optional = torch.tensor([9.0])
            model.register_buffer("new_buffer", torch.ones(3))
            raise RuntimeError("deliberate training failure")

        with self.assertRaisesRegex(RuntimeError, "deliberate training failure"):
            preview_update(
                model, optimizer, failing_step, self.risks(model),
                state_objects={"scheduler": scheduler},
            )
        after = capture_training_state(model, optimizer, state_objects={"scheduler": scheduler})
        self.assertEqual(before.digest, after.digest)
        self.assertIsNone(model.optional)
        self.assertNotIn("new_buffer", model._buffers)

    def test_risk_exception_rolls_back_completed_optimizer_step(self):
        model, optimizer, scheduler, step = self.warmed()
        before = capture_training_state(model, optimizer, state_objects={"scheduler": scheduler})

        def failing_risk():
            model(self.x)
            random.random()
            np.random.rand()
            raise ValueError("deliberate risk failure")

        with self.assertRaisesRegex(ValueError, "deliberate risk failure"):
            preview_update(
                model, optimizer, step, {"bad": failing_risk},
                state_objects={"scheduler": scheduler},
            )
        after = capture_training_state(model, optimizer, state_objects={"scheduler": scheduler})
        self.assertEqual(before.digest, after.digest)

    def test_before_after_risks_use_common_random_numbers(self):
        model, optimizer, scheduler, _ = self.warmed()
        result = preview_update(
            model, optimizer, lambda: None, self.risks(model),
            state_objects={"scheduler": scheduler},
        )
        for response in result.risks.values():
            self.assertEqual(response.before, response.after)
            self.assertEqual(response.finite_change, 0.0)
        self.assertEqual(result.update_l2, 0.0)

    def test_frozen_mutation_is_rejected_with_reload_instruction(self):
        model, optimizer, scheduler, _ = self.warmed()

        def corrupt_frozen():
            with torch.no_grad():
                model.frozen.add_(1)

        with self.assertRaisesRegex(FrozenParameterMutationError, "reload the model"):
            preview_update(
                model, optimizer, corrupt_frozen, self.risks(model),
                state_objects={"scheduler": scheduler},
            )

    def test_disconnected_risk_raises_and_restores_state(self):
        model, optimizer, scheduler, step = self.warmed()
        before = capture_training_state(model, optimizer, state_objects={"scheduler": scheduler})
        with self.assertRaisesRegex(ValueError, "disconnected"):
            preview_update(
                model, optimizer, step, {"bad": lambda: torch.tensor(0.0)},
                state_objects={"scheduler": scheduler},
            )
        after = capture_training_state(model, optimizer, state_objects={"scheduler": scheduler})
        self.assertEqual(before.digest, after.digest)

    def test_external_optimizer_parameter_is_rejected(self):
        model = MutableDropoutModel()
        external = nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.AdamW([*model.parameters(), external])
        with self.assertRaisesRegex(ValueError, "outside the supplied model"):
            capture_training_state(model, optimizer)

    def test_portable_checkpoint_roundtrip_preserves_future_step_bitwise(self):
        model, optimizer, scheduler, step = self.warmed()
        snapshot = capture_training_state(model, optimizer, state_objects={"scheduler": scheduler})
        stream = io.BytesIO()
        torch.save(snapshot.checkpoint_payload(), stream)
        stream.seek(0)
        payload = torch.load(stream, map_location="cpu", weights_only=True)
        step()
        expected = state_digest(model, optimizer, state_objects={"scheduler": scheduler})
        load_training_state_dict(model, optimizer, payload, state_objects={"scheduler": scheduler})
        self.assertEqual(snapshot.digest, state_digest(model, optimizer, state_objects={"scheduler": scheduler}))
        step()
        self.assertEqual(expected, state_digest(model, optimizer, state_objects={"scheduler": scheduler}))

    def test_optimizer_state_dtype_survives_reload(self):
        model, optimizer, scheduler, step = self.warmed()
        snapshot = capture_training_state(model, optimizer, state_objects={"scheduler": scheduler})
        dtypes = {
            (index, key): value.dtype
            for index, values in optimizer.state_dict()["state"].items()
            for key, value in values.items()
            if isinstance(value, torch.Tensor)
        }
        self.assertIn(torch.float32, dtypes.values())  # Adam's scalar step state.
        self.assertIn(torch.float64, dtypes.values())  # Parameter-shaped moments.
        preview_update(model, optimizer, step, self.risks(model), state_objects={"scheduler": scheduler})
        observed = {
            (index, key): value.dtype
            for index, values in optimizer.state_dict()["state"].items()
            for key, value in values.items()
            if isinstance(value, torch.Tensor)
        }
        self.assertEqual(dtypes, observed)
        self.assertEqual(snapshot.digest, state_digest(model, optimizer, state_objects={"scheduler": scheduler}))


if __name__ == "__main__":
    unittest.main()
