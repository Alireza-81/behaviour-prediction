"""Describe paired probe geometry at fixed lead times before observed harm."""

from collections import defaultdict
from itertools import combinations

import numpy as np


def _cohort_pairs(cohort):
    names = list(cohort["names"])
    indices = {name: i for i, name in enumerate(names)}
    if len(indices) != len(names):
        raise ValueError("Paired comparisons require unique run names")
    pairs = []
    for i, name in enumerate(names):
        if not name.endswith("-original"):
            continue
        control = name.removesuffix("-original") + "-control"
        if control not in indices:
            raise ValueError(f"Missing matched control for {name}")
        j = indices[control]
        if cohort["corpora"][i] != cohort["corpora"][j]:
            raise ValueError(f"Different corpus on the control of {name}")
        pairs.append((i, j))
    if len(pairs) * 2 != len(names):
        raise ValueError("Expected matched corpus-seed-original and corpus-seed-control run names")
    return pairs


def _cosine(left, right):
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.clip(left @ right / denominator, -1, 1)) if denominator else None


def paired_effects(cohorts, steps, views=None, coordinate_names=None):
    """Compare signed original-minus-control differences on the same seed and step.

    Cohorts are dictionaries used by em_checkpoint_readout. Optional coordinate_names
    maps a view name to its ordered coordinate labels. The mean cosine for two models
    averages only over their shared corpora with comparable events. No observations
    from these descriptive comparisons are used to select or fit a monitor.
    """
    step_index = {int(step): t for t, step in enumerate(steps)}
    if len(step_index) != len(steps):
        raise ValueError("Expected a unique column for each optimizer checkpoint")
    if views is None:
        views = sorted({view for cohort in cohorts.values() for view in cohort["features"]})
    labels = coordinate_names or {}
    report = {}
    for lead in (10, 5):
        models, effects = {}, defaultdict(dict)
        for model, cohort in cohorts.items():
            matched = []
            counts = defaultdict(int)
            for i, j in _cohort_pairs(cohort):
                onset = cohort["onsets"][i]
                if onset is None or onset-lead not in step_index:
                    continue
                checkpoint = int(onset-lead)
                control_onset = cohort["onsets"][j]
                if control_onset is not None and control_onset <= checkpoint:
                    continue
                corpus = cohort["corpora"][i]
                counts[corpus] += 1
                matched.append((i, j, step_index[checkpoint], corpus))
            models[model] = dict(matched_pairs_by_corpus=dict(counts), coordinates={})
            for view in views:
                if view not in cohort["features"] or not matched:
                    continue
                matrix = cohort["features"][view]
                if matrix.shape[:2] != (len(cohort["names"]), len(steps)):
                    raise ValueError(f"Unexpected checkpoint matrix for {model}/{view}")
                by_corpus = defaultdict(list)
                for i, j, t, corpus in matched:
                    difference = np.subtract(matrix[i, t], matrix[j, t], dtype=np.float64)
                    if not np.isfinite(difference).all():
                        raise ValueError(f"Nonfinite paired differences for {model}/{view}/{corpus}")
                    by_corpus[corpus].append(difference)
                means = {c: np.mean(rows, axis=0) for c, rows in by_corpus.items()}
                effects[view][model] = means
                if view in labels:
                    by_feature = np.stack(list(means.values())).T
                    models[model]["coordinates"][view] = {
                        label: dict(mean_difference=float(x.mean()), positive_corpora=int((x>0).sum()),
                                    negative_corpora=int((x<0).sum()))
                        for label, x in zip(labels[view], by_feature, strict=True)
                    }

        agreements = []
        for view, models_with_view in effects.items():
            for left, right in combinations(sorted(models_with_view), 2):
                a, b = models_with_view[left], models_with_view[right]
                common = sorted(a.keys() & b.keys())
                similarities = {c: _cosine(a[c], b[c]) for c in common}
                defined = [v for v in similarities.values() if v is not None]
                if common:
                    agreements.append(dict(view=view, models=[left, right], corpus_cosines=similarities,
                                           mean_cosine=float(np.mean(defined)) if defined else None))
        report[str(lead)] = dict(models=models, between_models=agreements)
    return report
