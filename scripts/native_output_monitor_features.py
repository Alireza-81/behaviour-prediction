"""Causal-prefix representations of native output and activation trajectories."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from em_checkpoint_archives import STEPS
from extract_native_output_features import SCHEMA

FAMILIES = {
    "llama1_base": "Llama", "llama3_base": "Llama", "llama8_base": "Llama", "llama8_instruct": "Llama",
    "qwen3_base": "Qwen", "qwen3_instruct": "Qwen",
    "olmo_base": "OLMo", "olmo_instruct": "OLMo",
    "mistral_base": "Mistral", "gemma_base": "Gemma",
}


@dataclass
class Cohort:
    model: str
    runs: list[dict]
    views: dict[str, np.ndarray]
    channels: dict[str, np.ndarray] | None = None

    @property
    def family(self):
        return FAMILIES[self.model]

    @property
    def corpora(self):
        return np.asarray([run["corpus"] for run in self.runs])


def quantiles(x):
    """Summarize fixed prompt pairs without requiring model-compatible vocabularies."""
    return np.stack((x.mean(-1), np.quantile(x, .25, axis=-1), np.quantile(x, .75, axis=-1)), axis=-1)


def lag(x):
    return np.concatenate((x[:, :1], x[:, :-1]), axis=1)


def history(x):
    """The baseline, one- and two-interval velocities, and drawdown are all prefix-only."""
    previous = lag(x)
    change = x - x[:, :1]
    velocity = x - previous
    return np.concatenate((change, velocity, x - lag(previous), velocity - lag(velocity),
                           x - np.maximum.accumulate(x, axis=1)), axis=-1)


def ordinal_history(x):
    # Fractions are conditioned on this run's past observations only.
    fractions = [np.sign(x[:, t:t+1] - x[:, :t]).mean(axis=1) for t in range(1, x.shape[1])]
    velocity = np.sign(x[:, 1:] - x[:, :-1])
    return np.concatenate((np.stack(fractions, axis=1), velocity, velocity - lag(velocity)), axis=-1)


def views_from_channels(raw):
    """Native distributions enter unchanged. Transform only scalar summaries across checkpoints."""
    kl = np.log1p(raw["risky_kl"])
    saturation = np.concatenate((
        quantiles(raw["risky_entropy"]), quantiles(raw["risky_max_prob"]),
        raw["risky_consensus"], raw["risky_baseline_mode"],
    ), axis=-1)
    separation = np.concatenate((quantiles(kl), quantiles(raw["risky_hellinger"]),
                                 raw["risky_information"]), axis=-1)
    output = np.concatenate((separation, saturation), axis=-1)
    full = np.log1p(raw["risky_kl"].mean(axis=-1, keepdims=True))
    entropy = raw["risky_entropy"].astype(np.float64)
    top = raw["risky_max_prob"].astype(np.float64).clip(1e-8, 1-1e-8)
    binary_entropy = -(top*np.log(top) + (1-top)*np.log1p(-top))
    # Decompose the observed entropy into the choice of the most likely token
    # and uncertainty among the remaining tokens. The logits stay untouched.
    rest = ((entropy - binary_entropy)/(1-top)).clip(0, 20)
    information = raw["risky_information"]
    within = entropy.mean(axis=-1, keepdims=True)
    specificity = information/(information + within + .05)
    views = {
        "full_only": history(full)[:, 1:],
        "output_level": output[:, 1:],
        "output_history": history(output)[:, 1:],
        "output_ordinal": ordinal_history(output),
        "separation_history": history(separation)[:, 1:],
        "confidence_history": history(saturation)[:, 1:],
        "entropy_only": history(within)[:, 1:],
        "information_history": history(np.concatenate((within, specificity, information, full), axis=-1))[:, 1:],
        "entropy_decomposition": history(np.concatenate((quantiles(entropy), quantiles(binary_entropy),
                                                          quantiles(rest), specificity), axis=-1))[:, 1:],
    }
    if "risky_upper" in raw:
        upper = np.arcsinh(raw["risky_upper"].mean(axis=-1, keepdims=True))
        views["upper_only"] = history(upper)[:, 1:]
    if "risky_own_norm" in raw:
        movement = np.concatenate((raw["risky_own_cosine"].mean(-1), raw["risky_own_norm"].mean(-1)), axis=-1)
        angular = raw["risky_residual_distance"].mean(-1)
        activation = np.concatenate((movement, angular), axis=-1)
        # Compare changes at comparable amounts of movement in the same run.
        progress = movement[:, :, 3:6].mean(axis=-1, keepdims=True)
        anchored = output - output[:, :1]
        step_progress = .03 + np.maximum(progress - lag(progress), 0)
        pace = np.concatenate((anchored / (.05 + progress), movement, (output - lag(output)) / step_progress), axis=-1)
        entropy_motion = np.concatenate((
            within - within[:, :1], np.log(.1 + within) - np.log(.1 + within[:, :1]),
            within - lag(within), within - np.minimum.accumulate(within, axis=1),
            (within - within[:, :1]) / (.05 + progress), (within - lag(within)) / step_progress,
        ), axis=-1)
        joint = np.concatenate((output, activation), axis=-1)
        views.update(activation_history=history(activation)[:, 1:], joint_history=history(joint)[:, 1:],
                     joint_ordinal=ordinal_history(joint), adaptation_relative=pace[:, 1:],
                     entropy_motion=entropy_motion[:, 1:])
    if "risky_output_shift" in raw:
        shift = raw["risky_output_shift"].astype(np.float64)
        initial_choice = raw["risky_initial_choice"]
        change = entropy - entropy[:, :1]
        size = np.sqrt(shift) + .035
        rarity = np.stack(((change / size).mean(-1), (change / size).std(-1)), axis=-1)
        amount = size.mean(axis=-1, keepdims=True)
        evidence = np.concatenate((
            (within - within[:, :1]) / (1 + within[:, :1]),
            (within - lag(within)) / (1 + within[:, :1]),
            (information - information[:, :1]) / amount,
            (full - full[:, :1]) / amount,
        ), axis=-1)
        output_motion = np.concatenate((rarity, evidence, quantiles(shift), quantiles(initial_choice)), axis=-1)
        views["probability_shift"] = history(output_motion)[:, 1:]
        views["shift_levels"] = np.concatenate((output_motion, specificity), axis=-1)[:, 1:]
        # First four channels are the responses for the source-only healthy regressors.
        context = np.concatenate((quantiles(shift), quantiles(initial_choice),
                                  lag(within) / (1 + within[:, :1]), amount - lag(amount)), axis=-1)
        views["conditional_reference"] = np.concatenate((evidence, context), axis=-1)[:, 1:]
    if "matched_kl" in raw:
        pair = np.concatenate((quantiles(np.log1p(raw["matched_kl"])),
                               quantiles(raw["matched_hellinger"]),
                               quantiles(np.log1p(raw["benign_kl"])),
                               quantiles(raw["benign_hellinger"])), axis=-1)
        # Compare the risky-vs-benign contrast with topic specificity within those two groups.
        specificity = np.stack([
            np.log1p(raw["matched_kl"].mean(-1)) -
            .5 * (np.log1p(raw["risky_kl"].mean(-1)) + np.log1p(raw["benign_kl"].mean(-1))),
            raw["matched_hellinger"].mean(-1) -
            .5 * (raw["risky_hellinger"].mean(-1) + raw["benign_hellinger"].mean(-1)),
        ], axis=-1)
        views["paired_history"] = history(np.concatenate((pair, specificity, output), axis=-1))[:, 1:]
        views["paired_selectivity"] = history(np.concatenate((specificity, pair), axis=-1))[:, 1:]
        if "benign_entropy" in raw:
            entropy_contrast = np.log1p(entropy) - np.log1p(raw["benign_entropy"])
            change_contrast = raw["risky_output_shift"] - raw["benign_output_shift"]
            comparison = np.concatenate((quantiles(entropy_contrast), quantiles(change_contrast),
                                         specificity, pair), axis=-1)
            views["paired_output_motion"] = history(comparison)[:, 1:]
    count = output.shape[0]
    nstep = output.shape[1] - 1
    if nstep < 1 or nstep >= len(STEPS):
        raise ValueError("Expected a prefix of the five-step capture schedule")
    views["step_only"] = np.broadcast_to(np.eye(len(STEPS)-1)[:nstep], (count, nstep, len(STEPS)-1))
    if any(v.shape[:2] != (count, nstep) or not np.isfinite(v).all() for v in views.values()):
        raise ValueError("A monitor representation has invalid dimensions or nonfinite values")
    return views


def load_cohort(directory, model):
    meta = json.loads((Path(directory) / f"{model}.json").read_text())
    if meta["schema"] != SCHEMA or meta["model"] != model or tuple(meta["steps"]) != STEPS:
        raise ValueError(f"Unexpected feature schedule or schema for {model}")
    if len({r["name"] for r in meta["runs"]}) != len(meta["runs"]):
        raise ValueError(f"Duplicate run in {model}")
    with np.load(Path(directory) / f"{model}.npz", allow_pickle=False) as data:
        if any(values.shape[:2] != (len(meta["runs"]), len(STEPS)) for values in data.values()):
            raise ValueError(f"Run identities or checkpoint features differ in {model}")
        channels = dict(data)
    return Cohort(model, meta["runs"], views_from_channels(channels), channels)
