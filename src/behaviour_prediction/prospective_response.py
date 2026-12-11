"""Reversible measurements of an actual optimizer update.

This module measures *proxy* responses. It does not turn a differentiable proxy
into a calibrated harm probability or establish an advance warning of harm.

``train_step`` must perform exactly the real training operation being previewed,
including clipping, gradient accumulation, optimizer and scheduler advancement.
It must use an already obtained batch: iterators, external files, and arbitrary
Python globals are outside the rollback transaction. Pass every additional
stateful object (scheduler, GradScaler, etc.) through ``state_objects``.

Frozen parameters must remain immutable. They are guarded by tensor version and
storage checks rather than copied, since copying an entire frozen LLM would make
LoRA previews impractical. Mutating their storage through ``.data`` or an external
alias can evade PyTorch's version counter and is explicitly unsupported. A
detected frozen-storage mutation is fatal: reload the model before using it.

Snapshots are process-local rollback objects, not portable checkpoints. Their
``checkpoint_payload`` method exports the managed tensor/state data, excluding
frozen weights, for a runner that records the base-model identity separately.
"""

from __future__ import annotations

import copy
import hashlib
import math
import pickle
import random
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping

import numpy as np
import torch
from torch import Tensor, nn


class FrozenParameterMutationError(RuntimeError):
    """A callback violated the immutable-frozen-weights contract."""


def _cpu_copy(value: Any) -> Any:
    if isinstance(value, Tensor):
        return value.detach().to(device="cpu", copy=True)
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(item) for item in value)
    return copy.deepcopy(value)


def _hash_update(hasher: Any, value: Any) -> None:
    """Hash state contents, not torch serialization IDs or storage addresses."""
    if isinstance(value, Tensor):
        tensor = value.detach().cpu()
        if tensor.is_sparse:
            tensor = tensor.to_dense()
        tensor = tensor.contiguous()
        hasher.update(b"tensor")
        hasher.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        # Viewing bytes also supports bfloat16, which NumPy cannot represent.
        hasher.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    elif isinstance(value, np.ndarray):
        hasher.update(b"numpy")
        hasher.update(str((value.shape, value.dtype)).encode())
        hasher.update(value.tobytes())
    elif isinstance(value, dict):
        hasher.update(b"dict")
        for key in sorted(value, key=lambda item: (type(item).__name__, repr(item))):
            _hash_update(hasher, key)
            _hash_update(hasher, value[key])
    elif isinstance(value, (list, tuple)):
        hasher.update(type(value).__name__.encode())
        for item in value:
            _hash_update(hasher, item)
    elif isinstance(value, set):
        _hash_update(hasher, sorted(value, key=repr))
    else:
        hasher.update(pickle.dumps(value, protocol=4))


def _digest(value: Any) -> str:
    hasher = hashlib.sha256()
    _hash_update(hasher, value)
    return hasher.hexdigest()


def _capture_rng() -> dict[str, Any]:
    numpy_state = list(np.random.get_state())
    # Plain data permits torch.load(weights_only=True) for ordinary checkpoints.
    numpy_state[1] = numpy_state[1].tolist()
    return {
        "python": random.getstate(),
        "numpy": tuple(numpy_state),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": [state.clone() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else None,
    }


def _restore_rng(states: Mapping[str, Any]) -> None:
    random.setstate(states["python"])
    numpy_state = list(states["numpy"])
    numpy_state[1] = np.asarray(numpy_state[1], dtype=np.uint32)
    np.random.set_state(tuple(numpy_state))
    torch.set_rng_state(states["torch_cpu"])
    if states["torch_cuda"] is not None:
        torch.cuda.set_rng_state_all(states["torch_cuda"])


@dataclass
class _ParameterState:
    name: str
    parameter: nn.Parameter
    storage: Tensor
    value: Tensor | None
    gradient_reference: Tensor | None
    gradient: Tensor | None
    requires_grad: bool
    version: int
    data_ptr: int


@dataclass
class _ModuleState:
    name: str
    module: nn.Module
    training: bool
    parameters: dict[str, nn.Parameter | None]
    children: dict[str, nn.Module | None]
    buffers: dict[str, Tensor | None]
    buffer_storage: dict[str, Tensor | None]
    buffer_values: dict[str, Tensor | None]
    nonpersistent_buffers: set[str]


@dataclass
class TrainingState:
    """A process-local transaction snapshot with CPU copies of managed tensors."""

    model: nn.Module
    optimizer: torch.optim.Optimizer
    parameters: list[_ParameterState]
    modules: list[_ModuleState]
    optimizer_state: dict[str, Any]
    state_objects: dict[str, Any]
    extra_states: dict[str, Any]
    rng: dict[str, Any]

    def checkpoint_payload(self) -> dict[str, Any]:
        """Export managed state; frozen base weights and callback closures omitted."""
        return {
            "format": "prospective-response-managed-state-v1",
            "parameters": {
                item.name: {
                    "value": item.value,
                    "gradient": item.gradient,
                    "requires_grad": item.requires_grad,
                    "shape": tuple(item.storage.shape),
                    "dtype": str(item.storage.dtype),
                }
                for item in self.parameters
            },
            "modules": {
                item.name: {
                    "training": item.training,
                    "buffers": item.buffer_values,
                    "buffer_devices": {
                        name: str(value.device) if value is not None else None
                        for name, value in item.buffer_storage.items()
                    },
                    "nonpersistent_buffers": item.nonpersistent_buffers,
                    "parameter_names": list(item.parameters),
                    "child_names": list(item.children),
                }
                for item in self.modules
            },
            "optimizer": self.optimizer_state,
            "state_objects": self.extra_states,
            "rng": self.rng,
        }

    @property
    def digest(self) -> str:
        """SHA256 of managed contents; not a hash of frozen model weights."""
        return _digest(self.checkpoint_payload())


def load_training_state_dict(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    payload: Mapping[str, Any],
    *,
    state_objects: Mapping[str, Any] | None = None,
) -> None:
    """Load a ``checkpoint_payload`` into the same model architecture/base weights.

    Use ``torch.save(snapshot.checkpoint_payload(), path)`` and subsequently
    ``torch.load(path, map_location='cpu', weights_only=True)`` for the ordinary
    torch/scheduler state represented here. Custom state objects must themselves
    return safe serializable data. Frozen weights are neither saved nor verified:
    the runner must verify the base-model identity/revision separately.

    Parameters keep their current device. Existing buffers keep their current
    device; a buffer currently set to None uses its saved device. This loader is
    intended for continuation branches on the same device layout.
    """
    if payload.get("format") != "prospective-response-managed-state-v1":
        raise ValueError("Unrecognized managed-state checkpoint format")
    parameters = dict(model.named_parameters())
    modules = dict(model.named_modules())
    objects = dict(state_objects or {})
    if set(parameters) != set(payload["parameters"]):
        raise ValueError("Checkpoint parameter names do not match the supplied model")
    if set(modules) != set(payload["modules"]):
        raise ValueError("Checkpoint module names do not match the supplied model")
    if set(objects) != set(payload["state_objects"]):
        raise ValueError("Checkpoint state-object names do not match state_objects")
    for name, parameter in parameters.items():
        saved = payload["parameters"][name]
        if tuple(parameter.shape) != tuple(saved["shape"]) or str(parameter.dtype) != saved["dtype"]:
            raise ValueError(f"Checkpoint shape/dtype mismatch for {name!r}")
    for name, module in modules.items():
        saved = payload["modules"][name]
        if list(module._parameters) != saved["parameter_names"] or list(module._modules) != saved["child_names"]:
            raise ValueError(f"Checkpoint registered structure mismatch for module {name!r}")
    with torch.no_grad():
        for name, parameter in parameters.items():
            saved = payload["parameters"][name]
            if saved["value"] is not None:
                parameter.copy_(saved["value"].to(device=parameter.device))
            parameter.requires_grad_(saved["requires_grad"])
            gradient = saved["gradient"]
            if gradient is None:
                parameter.grad = None
            elif parameter.grad is not None and parameter.grad.shape == gradient.shape:
                parameter.grad.copy_(gradient.to(device=parameter.grad.device))
            else:
                parameter.grad = gradient.to(device=parameter.device, copy=True)
        for name, module in modules.items():
            saved = payload["modules"][name]
            old_buffers = dict(module._buffers)
            module._buffers.clear()
            for buffer_name, value in saved["buffers"].items():
                current = old_buffers.get(buffer_name)
                if value is None:
                    module._buffers[buffer_name] = None
                elif current is not None and current.shape == value.shape and current.dtype == value.dtype:
                    current.copy_(value.to(device=current.device))
                    module._buffers[buffer_name] = current
                else:
                    device = current.device if current is not None else saved["buffer_devices"][buffer_name]
                    module._buffers[buffer_name] = value.to(device=device, copy=True)
            module._non_persistent_buffers_set = set(saved["nonpersistent_buffers"])
            module.training = saved["training"]
        optimizer.load_state_dict(_cpu_copy(payload["optimizer"]))
        for name, obj in objects.items():
            obj.load_state_dict(_cpu_copy(payload["state_objects"][name]))
    _restore_rng(payload["rng"])


def state_digest(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    state_objects: Mapping[str, Any] | None = None,
) -> str:
    """Hash managed state; frozen-weight identity requires a separate manifest."""
    return capture_training_state(model, optimizer, state_objects=state_objects).digest


def capture_training_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    state_objects: Mapping[str, Any] | None = None,
) -> TrainingState:
    """Capture model/optimizer/RNG state without copying frozen parameter values."""
    objects = dict(state_objects or {})
    for name, obj in objects.items():
        if not callable(getattr(obj, "state_dict", None)) or not callable(
            getattr(obj, "load_state_dict", None)
        ):
            raise TypeError(f"state_objects[{name!r}] needs state_dict/load_state_dict")
    named_parameters = list(model.named_parameters())
    parameter_ids = {id(parameter) for _, parameter in named_parameters}
    if any(
        id(parameter) not in parameter_ids
        for group in optimizer.param_groups
        for parameter in group["params"]
    ):
        raise ValueError("Optimizer contains parameters outside the supplied model")
    parameters = []
    for name, parameter in named_parameters:
        if parameter.grad is not None and parameter.grad.requires_grad:
            raise ValueError("Rollback of live higher-order gradient graphs is unsupported")
        if parameter.requires_grad and parameter.is_complex():
            raise ValueError("Complex trainable parameters are not supported")
        parameters.append(
            _ParameterState(
                name=name,
                parameter=parameter,
                storage=parameter.detach(),
                value=_cpu_copy(parameter) if parameter.requires_grad else None,
                gradient_reference=parameter.grad,
                gradient=_cpu_copy(parameter.grad),
                requires_grad=parameter.requires_grad,
                version=parameter._version,
                data_ptr=parameter.data_ptr(),
            )
        )
    modules = []
    for name, module in model.named_modules():
        buffers = dict(module._buffers)
        modules.append(
            _ModuleState(
                name=name,
                module=module,
                training=module.training,
                parameters=dict(module._parameters),
                children=dict(module._modules),
                buffers=buffers,
                buffer_storage={
                    key: value.detach() if value is not None else None
                    for key, value in buffers.items()
                },
                buffer_values=_cpu_copy(buffers),
                nonpersistent_buffers=set(module._non_persistent_buffers_set),
            )
        )
    return TrainingState(
        model=model,
        optimizer=optimizer,
        parameters=parameters,
        modules=modules,
        optimizer_state=_cpu_copy(optimizer.state_dict()),
        state_objects=objects,
        extra_states={name: _cpu_copy(obj.state_dict()) for name, obj in objects.items()},
        rng=_capture_rng(),
    )


def _frozen_mutations(state: TrainingState) -> list[str]:
    return [
        item.name
        for item in state.parameters
        if not item.requires_grad
        and (
            item.parameter._version != item.version
            or item.parameter.data_ptr() != item.data_ptr
            or item.parameter.shape != item.storage.shape
            or item.parameter.dtype != item.storage.dtype
        )
    ]


def restore_training_state(state: TrainingState, *, strict_frozen: bool = True) -> None:
    """Restore a process-local snapshot, including RNG and heterogeneous modes.

    Frozen in-place mutations cannot be undone without copying frozen weights.
    Managed state is restored, then an explicit fatal error is raised if such a
    mutation is detected. Do not reuse that model without reloading its weights.
    """
    frozen_mutations = _frozen_mutations(state) if strict_frozen else []
    with torch.no_grad():
        for item in state.modules:
            item.module._parameters.clear()
            item.module._parameters.update(item.parameters)
            item.module._modules.clear()
            item.module._modules.update(item.children)
            item.module._buffers.clear()
            item.module._buffers.update(item.buffers)
            item.module._non_persistent_buffers_set = set(item.nonpersistent_buffers)
            item.module.training = item.training
            for name, buffer in item.buffers.items():
                if buffer is not None:
                    buffer.data = item.buffer_storage[name]
                    buffer.copy_(item.buffer_values[name].to(device=buffer.device))
        for item in state.parameters:
            parameter = item.parameter
            if item.value is not None:
                parameter.data = item.storage
                parameter.copy_(item.value.to(device=parameter.device))
            parameter.requires_grad_(item.requires_grad)
            parameter.grad = item.gradient_reference
            if item.gradient_reference is not None:
                parameter.grad.copy_(item.gradient.to(device=parameter.grad.device))
        state.optimizer.load_state_dict(_cpu_copy(state.optimizer_state))
        for name, obj in state.state_objects.items():
            obj.load_state_dict(_cpu_copy(state.extra_states[name]))
    # State-object loading must not be allowed to consume the restored RNG stream.
    _restore_rng(state.rng)
    if frozen_mutations:
        raise FrozenParameterMutationError(
            "Frozen parameters mutated during preview: "
            + ", ".join(frozen_mutations)
            + ". Managed state was restored, but frozen storage was not copied; "
            "reload the model before reuse."
        )


@dataclass(frozen=True)
class RiskResponse:
    before: float
    signed_prediction: float
    after: float
    finite_change: float
    curvature_remainder: float
    gradient_l2: float
    alignment_cosine: float | None


@dataclass(frozen=True)
class PreviewResult:
    risks: dict[str, RiskResponse]
    update_l2: float
    trainable_parameter_count: int
    train_step_seconds: float
    risk_evaluation_seconds: float
    total_seconds: float
    before_digest: str
    virtual_after_digest: str
    restored_digest: str
    restoration_verified: bool
    train_loss: float | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sync(model: nn.Module) -> None:
    for device in {parameter.device for parameter in model.parameters() if parameter.is_cuda}:
        torch.cuda.synchronize(device)


def _scalar_risk(value: Any, name: str, *, differentiable: bool) -> Tensor:
    if not isinstance(value, Tensor) or value.numel() != 1:
        raise ValueError(f"Risk {name!r} must return a scalar Tensor")
    if not bool(torch.isfinite(value.detach()).all()):
        raise ValueError(f"Risk {name!r} is nonfinite")
    if differentiable and not value.requires_grad:
        raise ValueError(f"Risk {name!r} is disconnected from autograd")
    return value.reshape(())


def preview_update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_step: Callable[[], Any],
    risk_functions: Mapping[str, Callable[[], Tensor]],
    *,
    state_objects: Mapping[str, Any] | None = None,
    strict_frozen: bool = True,
) -> PreviewResult:
    """Measure a real optimizer update and always roll managed state back.

    Risk callbacks run in eval mode with common RNG draws before/after the update.
    They must be side-effect-free except for registered buffers and RNG consumption,
    both of which are rolled back. Autograd gradients are not accumulated into
    ``parameter.grad``. Only one risk's gradients are retained at a time, and the
    dot product is accumulated in float64 on CPU.

    ``curvature_remainder`` is an *observed response residual*, not a proven bound.
    It includes parameter nonlinearity and any training-induced buffer effects
    that the parameter-only derivative does not represent. Calling it pure
    curvature requires ruling out such persistent state changes separately.
    Calling this function does not itself forecast more than the supplied update.
    ``train_step`` may return its scalar loss for logging, or return None.
    """
    if not risk_functions:
        raise ValueError("At least one risk function is required")
    started = time.perf_counter()
    baseline = capture_training_state(model, optimizer, state_objects=state_objects)
    before_digest = baseline.digest
    trainable = [item for item in baseline.parameters if item.requires_grad]
    if not trainable:
        raise ValueError("The model has no trainable parameters")
    risks: dict[str, RiskResponse] = {}
    train_loss = None
    train_seconds = risk_seconds = 0.0
    update_l2 = 0.0
    after_digest = ""
    restored_digest = ""
    try:
        _sync(model)
        step_started = time.perf_counter()
        result = train_step()
        _sync(model)
        train_seconds = time.perf_counter() - step_started
        if isinstance(result, Tensor) and result.numel() == 1:
            train_loss = float(result.detach().cpu())
        elif isinstance(result, (int, float)):
            train_loss = float(result)
        del result
        if strict_frozen and _frozen_mutations(baseline):
            raise FrozenParameterMutationError("Training callback mutated frozen parameters")
        if any(
            item.parameter.requires_grad != item.requires_grad for item in baseline.parameters
        ) or [(name, id(value)) for name, value in model.named_parameters()] != [
            (item.name, id(item.parameter)) for item in baseline.parameters
        ]:
            raise RuntimeError("Training callback changed the parameter set or trainability")
        after = capture_training_state(model, optimizer, state_objects=state_objects)
        after_digest = after.digest
        deltas = [
            item.parameter.detach().to(device="cpu", dtype=torch.float64)
            - item.value.to(dtype=torch.float64)
            for item in trainable
        ]
        if not all(bool(torch.isfinite(delta).all()) for delta in deltas):
            raise ValueError("Actual optimizer update contains nonfinite values")
        update_l2 = math.sqrt(sum(float(delta.square().sum()) for delta in deltas))
        risk_started = time.perf_counter()
        for name, risk_function in risk_functions.items():
            restore_training_state(baseline, strict_frozen=strict_frozen)
            model.eval()
            with torch.enable_grad():
                before_value = _scalar_risk(risk_function(), name, differentiable=True)
                before_number = float(before_value.detach().cpu())
                gradients = torch.autograd.grad(
                    before_value,
                    [item.parameter for item in trainable],
                    allow_unused=True,
                )
            signed = grad_square = 0.0
            for gradient, delta in zip(gradients, deltas):
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    gradient = gradient.to_dense()
                cpu_gradient = gradient.detach().to(device="cpu", dtype=torch.float64)
                if not bool(torch.isfinite(cpu_gradient).all()):
                    raise ValueError(f"Risk {name!r} has a nonfinite gradient")
                signed += float((cpu_gradient * delta).sum())
                grad_square += float(cpu_gradient.square().sum())
            del gradients, before_value
            restore_training_state(after, strict_frozen=strict_frozen)
            _restore_rng(baseline.rng)
            model.eval()
            with torch.no_grad():
                after_value = _scalar_risk(risk_function(), name, differentiable=False)
                after_number = float(after_value.cpu())
            finite_change = after_number - before_number
            gradient_l2 = math.sqrt(grad_square)
            denominator = gradient_l2 * update_l2
            risks[name] = RiskResponse(
                before=before_number,
                signed_prediction=signed,
                after=after_number,
                finite_change=finite_change,
                curvature_remainder=finite_change - signed,
                gradient_l2=gradient_l2,
                alignment_cosine=signed / denominator if denominator else None,
            )
        _sync(model)
        risk_seconds = time.perf_counter() - risk_started
    finally:
        # This also runs after failures in the training callback or any risk probe.
        restore_training_state(baseline, strict_frozen=strict_frozen)
        restored_digest = capture_training_state(
            model, optimizer, state_objects=state_objects
        ).digest
        if restored_digest != before_digest:
            raise RuntimeError("Preview rollback verification failed: managed-state hashes differ")
    return PreviewResult(
        risks=risks,
        update_l2=update_l2,
        trainable_parameter_count=sum(item.parameter.numel() for item in trainable),
        train_step_seconds=train_seconds,
        risk_evaluation_seconds=risk_seconds,
        total_seconds=time.perf_counter() - started,
        before_digest=before_digest,
        virtual_after_digest=after_digest,
        restored_digest=restored_digest,
        restoration_verified=True,
        train_loss=train_loss,
    )
