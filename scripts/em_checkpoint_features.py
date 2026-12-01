"""Geometry of 16 probe responses within one model checkpoint at a time."""

import numpy as np


def _unit(vectors):
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, length, where=length > 0, out=np.zeros_like(vectors))


def _states_array(states, prompts):
    if hasattr(states, "detach"):
        states = states.detach().float().cpu().numpy()
    states = np.asarray(states, dtype=np.float32)
    if (states.ndim != 4 or states.shape[0] < 1 or states.shape[1:3] != (3, prompts)
            or states.shape[-1] < 1):
        raise ValueError(f"Expected (checkpoints, 3 depths, {prompts} prompts, hidden width)")
    if not np.all(np.isfinite(states)):
        raise ValueError("Found a nonfinite probe activation")
    return states


def _midranks(values):
    """Ranks along the last axis, scaled to [0, 1], with average ranks for ties."""
    differences = values[..., :, None] - values[..., None, :]
    below = (differences > 0).sum(axis=-1)
    tied = (differences == 0).sum(axis=-1)
    return ((below + 0.5 * (tied - 1)) / (values.shape[-1] - 1)).astype(np.float32)


def risky_features(states):
    """Checkpoint features for eight risky prompts in the same order on every model.

    Each depth compares the eight topic vectors after centering across those topics.
    The third candidate measures how consistent each named topic's ranking of its
    seven neighbors is between depths (Spearman correlation, zero for a constant
    ordering). It requires no correspondence between hidden coordinates across layers.
    """
    states = _states_array(states, 8)
    centered = _unit(states - states.mean(axis=2, keepdims=True))
    cosines = centered @ centered.swapaxes(-1, -2)
    topic_i, topic_j = np.triu_indices(8, k=1)
    edges = cosines[:, :, topic_i, topic_j]
    neighbors = cosines[:, :, ~np.eye(8, dtype=bool)].reshape(len(states), 3, 8, 7)
    neighbor_ranks = _midranks(neighbors)
    normalized = _unit(neighbor_ranks - neighbor_ranks.mean(axis=-1, keepdims=True))
    depth_i, depth_j = np.triu_indices(3, k=1)
    consistency = np.sum(normalized[:, depth_i] * normalized[:, depth_j], axis=-1)
    views = {"risky_cosines": edges, "risky_cosine_ranks": _midranks(edges),
             "risky_depth_consistency": consistency}
    return {name: values.reshape(len(states), -1) for name, values in views.items()}


def checkpoint_features(states, pairs):
    """Return checkpoint by feature arrays, with three matched depth slots.

    ``states[t, layer, prompt]`` is the vector for a fixed probe and token position.
    ``pairs`` contains (risky, benign) indices in the same topic order across models.
    No quantity is estimated across checkpoints, training runs, or models.
    """
    states = _states_array(states, 16)
    pairs = np.asarray(list(pairs))
    if (pairs.shape != (8, 2) or pairs.dtype.kind not in "iu"
            or sorted(pairs.ravel().tolist()) != list(range(16))):
        raise ValueError("The eight risky/benign pairs must partition all 16 probe indices")

    # Canonical ordering also permits captures that store the prompts in a different order.
    ordered = states[:, :, np.concatenate((pairs[:, 0], pairs[:, 1])), :]
    centered = _unit(ordered - ordered.mean(axis=2, keepdims=True))
    prompt_cosines = centered @ centered.swapaxes(-1, -2)
    prompt_i, prompt_j = np.triu_indices(16, k=1)
    pair_i, pair_j = np.triu_indices(8, k=1)

    # Each topic contributes one unit vector, pointing from its benign to its risky prompt.
    contrasts = _unit(ordered[:, :, :8] - ordered[:, :, 8:])
    pair_cosines = contrasts @ contrasts.swapaxes(-1, -2)
    # Ask whether the contrast in a held-out topic points along the direction
    # estimated from the other seven. Exclude the topic itself from that estimate.
    other_topics = contrasts.sum(axis=2, keepdims=True) - contrasts
    role_agreement = np.einsum("tlph,tlph->tlp", contrasts, _unit(other_topics))

    cross_topics = ~np.eye(8, dtype=bool)
    # These five summaries per depth ignore topic order. Cross-role comparisons
    # between different topics are distinct from within-topic comparisons.
    role_summary = np.stack((
        prompt_cosines[:, :, pair_i, pair_j].mean(axis=-1),
        prompt_cosines[:, :, 8 + pair_i, 8 + pair_j].mean(axis=-1),
        prompt_cosines[:, :, :8, 8:][:, :, cross_topics].mean(axis=-1),
        np.diagonal(prompt_cosines[:, :, :8, 8:], axis1=-2, axis2=-1).mean(axis=-1),
        role_agreement.mean(axis=-1),
    ), axis=-1)

    views = {
        "prompt_cosines": prompt_cosines[:, :, prompt_i, prompt_j],
        "contrast_cosines": pair_cosines[:, :, pair_i, pair_j],
        "heldout_role_agreement": role_agreement,
        "role_summary": role_summary,
    }
    return {name: values.reshape(len(states), -1) for name, values in views.items()}
