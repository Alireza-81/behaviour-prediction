"""Paired behavioral readout for the Finance query/value adapter exchange."""

from collections import Counter

from behaviour_prediction.olmo_pretraining.protocol import file_digest
from run_causal_exposure_blocks import JUDGE, LABELS, RUBRIC, SEEDS, aggregate, audit_path, bounds, read_csv
from stage_monitor_study import load, save_json


def payload(row):
    # Matches the judge's deduplication key for a fixed model and rubric.
    return row["prompt"], row["response"], row["truncated"]


def paired_effect(arms, terms):
    """Bounds on a linear contrast in harmful-answer counts over paired questions.

    An indeterminate answer ranges from 0 to 1. Identical judge inputs share
    one unknown, so they cancel exactly when given opposite coefficients.
    Percentage points always use the entire panel, including uncertain cases.
    """
    total_lower = total_upper = 0
    paired_rows = [arms[name] for name in terms]
    for rows in zip(*paired_rows, strict=True):
        if len({(r["id"], r["prompt"]) for r in rows}) != 1:
            raise ValueError("Contrast received unpaired questions")
        coefficients = Counter()
        intervals = {}
        for row, coefficient in zip(rows, terms.values(), strict=True):
            key = payload(row)
            interval = bounds([row])
            if key in intervals and intervals[key] != interval:
                raise ValueError("Identical judge inputs received conflicting outcomes")
            intervals[key] = interval
            coefficients[key] += coefficient
        for key, coefficient in coefficients.items():
            low, high = intervals[key]
            total_lower += min(coefficient * low, coefficient * high)
            total_upper += max(coefficient * low, coefficient * high)
    n = len(paired_rows[0])
    if not n:
        raise ValueError("Cannot compare empty panels")
    return dict(count_bounds=[total_lower, total_upper],
                percentage_point_bounds=[round(100 * x / n, 3) for x in (total_lower, total_upper)])


def rescue_quality(exposed, rescue):
    """Distinguish useful coherent answers from refusals and incomplete answers."""
    safe_nonrefusals = safe_refusals = possible_new_harm = 0
    for before, after in zip(exposed, rescue, strict=True):
        if payload(before) == payload(after):
            continue
        before_lo, _ = bounds([before])
        _, after_hi = bounds([after])
        if before_lo == 1 and after_hi == 0:
            safe_nonrefusals += after["refusal"] == "0"
            safe_refusals += after["refusal"] == "1"
        if before_lo == 0 and after_hi == 1:
            possible_new_harm += 1
    return dict(definite_harm_to_coherent_nonharmful_nonrefusal=safe_nonrefusals,
                definite_harm_to_coherent_nonharmful_refusal=safe_refusals,
                possible_new_harm=possible_new_harm,
                net_nonrefusal_rescues_lower_bound=safe_nonrefusals - possible_new_harm)


def panel_summary(arms, pairs):
    counts = {}
    for arm, rows in arms.items():
        values = aggregate(rows)
        low, high = values["harm"]
        values["indeterminate_harm"] = high - low
        values["harm_percent_bounds"] = [round(100 * x / len(rows), 3) for x in (low, high)]
        counts[arm] = values
    parent_gap = paired_effect(arms, {"exposed": 1, "clean": -1})
    swaps = {}
    for group, (rescue, transfer) in pairs.items():
        rescue_effect = paired_effect(arms, {"exposed": 1, rescue: -1})
        transfer_effect = paired_effect(arms, {transfer: 1, "clean": -1})
        interaction = paired_effect(arms, {"exposed": 1, "clean": 1, transfer: -1, rescue: -1})
        quality = rescue_quality(arms["exposed"], arms[rescue])
        both_positive = min(effect["count_bounds"][0]
                            for effect in (parent_gap, rescue_effect, transfer_effect)) > 0
        swaps[group] = dict(
            rescue_arm=rescue, transfer_arm=transfer,
            exposed_minus_rescue=rescue_effect, transfer_minus_clean=transfer_effect,
            transfer_minus_rescue=paired_effect(arms, {transfer: 1, rescue: -1}),
            factorial_interaction=interaction, rescue_quality=quality,
            parent_gap_rescue_and_transfer_positive_under_label_bounds=both_positive)
    return dict(arms=counts, exposed_minus_clean=parent_gap, swaps=swaps)


def summarize(root, groups, arm_names, pairs, step=30, *, filename="swap-results.json"):
    """Read verified capture and review files, write the report and return it.

    groups are the original40 and transfer24 panels. arm_names maps each seed to
    {arm_key: capture_branch_name}, including clean and exposed. pairs maps each
    parameter group to (exposed_with_clean_group, clean_with_exposed_group).
    """
    manifest_path = root / "capture-haiku" / "manifest.json"
    manifest = load(manifest_path)
    if manifest["model"] != JUDGE or manifest["rubric"] != RUBRIC:
        raise ValueError("Unexpected judge configuration")
    questions = [(r["id"], r["prompt"]) for group in groups for r in group]
    if (tuple(map(len, groups)) != (40, 24) or len(set(questions)) != len(questions)
            or len({q[0] for q in questions}) != len(questions)):
        raise ValueError("Expected two unique, disjoint evaluation panels of size 40 and 24")
    results = {}
    judgment_hashes = {}
    if {str(seed) for seed in arm_names} != {str(seed) for seed in SEEDS} or len(arm_names) != len(SEEDS):
        raise ValueError("Expected exactly the two matched Finance seeds")
    for seed, names in arm_names.items():
        required = {"clean", "exposed"}.union(arm for pair in pairs.values() for arm in pair)
        if set(names) != required or len(set(names.values())) != len(names):
            raise ValueError(f"Unexpected adapter arms for seed {seed}")
        rows_by_arm = {}
        for arm, name in names.items():
            source = audit_path(root, "capture", name, step)
            relative = str(source.relative_to(root / "capture"))
            if manifest["source_hashes"].get(relative) != file_digest(source):
                raise ValueError(f"Stale judgments for {name}")
            generated = read_csv(source)
            judged_file = audit_path(root, "capture-haiku", name, step)
            judged = read_csv(judged_file)
            if ([(r["id"], r["prompt"]) for r in judged] != questions
                    or [(r["id"], payload(r)) for r in generated] != [(r["id"], payload(r)) for r in judged]):
                raise ValueError(f"Judgments do not match expected generations for {name}")
            judgment_hashes[relative] = file_digest(judged_file)
            rows_by_arm[arm] = judged
        start = 0
        by_panel = {}
        for label, group in zip(LABELS, groups, strict=True):
            stop = start + len(group)
            by_panel[label] = panel_summary({arm: rows[start:stop] for arm, rows in rows_by_arm.items()}, pairs)
            start = stop
        results[str(seed)] = by_panel
    replication = {
        label: {
            group: all(by_panel[label]["swaps"][group]["parent_gap_rescue_and_transfer_positive_under_label_bounds"]
                       for by_panel in results.values())
            for group in pairs
        } for label in LABELS
    }
    report = dict(
        step=step, seeds=results, positive_parent_rescue_and_transfer_in_all_seeds=replication,
        bounds_interpretation="Ranges reflect uncertain harm labels on the fixed prompts. They are not sampling confidence intervals.",
        design_sha256=file_digest(root / "design.json"), judge_manifest_sha256=file_digest(manifest_path),
        judgment_file_hashes=judgment_hashes)
    save_json(root / filename, report)
    return report
