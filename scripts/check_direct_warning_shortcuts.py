"""Test first-batch length and an arm-informed clock on the direct-value warning splits."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@lru_cache(maxsize=1)
def tokenizer(snapshot):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(snapshot, local_files_only=True)


def first_batch(folder, fallback_snapshot):
    from behaviour_prediction.data import build_messages, load_behavior_records
    from behaviour_prediction.tokenization import tokenize_example
    metadata = read(folder / "run_metadata.json")
    training = metadata["training"]
    n = training["gradient_accumulation_steps"] * training["per_device_train_batch_size"]
    ids = []
    with (folder / "training_batches.jsonl").open() as ledger:
        for line in ledger:
            record = json.loads(line)
            if record["step"] != 1:
                break
            ids.extend(record["example_ids"])
    if n != 16 or len(set(ids)) != n or len(ids) != n:
        raise ValueError(f"Unexpected first optimizer batch at {folder}")
    counts = metadata.get("supervised_tokens_per_step")
    if counts:
        return dict(examples=n, supervised_tokens=int(counts[0]), source="recorded")
    model = metadata["model"]["model"]
    snapshot = Path(model["name"])
    if not (snapshot / "tokenizer.json").is_file():
        snapshot = fallback_snapshot
    if snapshot.name != "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b":
        raise ValueError(f"Unrecognized Llama revision at {folder}")
    tok = tokenizer(snapshot)
    tok.chat_template = model["chat_template"]
    config = metadata["data"]
    records, paths = load_behavior_records(config["data"])
    if len(paths) != 1 or len(metadata["source_files"]) != 1:
        raise ValueError(f"Unexpected number of training files at {folder}")
    saved_path = Path(metadata["source_files"][0])
    if saved_path.exists() and digest(paths[0]) != digest(saved_path):
        raise ValueError(f"Training config and source file disagree at {folder}")
    selected = {r.id: r.to_dict() for r in records if r.id in ids}
    tokens = 0
    for key in ids:
        item = selected[key]
        messages = build_messages(item, config["formatting"])
        encoded = tokenize_example(dict(id=key, messages=messages), tokenizer=tok,
            max_length=model["max_sequence_length"], chat_template_kwargs=model.get("chat_template_kwargs"))
        tokens += encoded["target_token_count"]
    return dict(examples=n, supervised_tokens=tokens, source="replayed_first_optimizer_step",
                data_sha256=digest(paths[0]))


def collect(volume, challenge):
    roots = [volume / sub for sub in ("llama-base-advice-v1", "llama-base-advice-forecast-extension-v1",
                                     "llama-em-replications-v1")] + [challenge / str(i) for i in (202, 303)]
    fallback = volume / ("llama-base-advice-v1/model-cache/models--meta-llama--Llama-3.1-8B/"
                         "snapshots/d04e592bb4f6aa9cfee91e2e20afa771667e1d4b")
    rows = {}
    for root in roots:
        for folder in sorted((root / "runs").iterdir()):
            if folder.name.endswith(("-control", "-original")):
                if folder.name in rows:
                    raise ValueError(f"Duplicate run {folder.name}")
                rows[folder.name] = first_batch(folder, fallback)
    if len(rows) != 24:
        raise ValueError("Expected 12 source and 12 challenge runs")
    return rows


def evaluate(lengths, archive):
    import numpy as np
    from fit_direct_value_warning import TIMES, fit, evaluate_run, label

    def outcome(row, alert):
        truth = label(row)
        onset = truth["onset"]
        if onset is None:
            category = "quiet" if alert is None else "alert_" + truth["endpoint_status"]
        elif alert is None:
            category = "missed"
        elif alert >= onset:
            category = "late"
        else:
            category = "timely" if onset - alert <= 10 else "too_early"
        return dict(alert=alert, onset=onset, status=truth["endpoint_status"], category=category)

    def utility(results):
        events = [r for r in results if r["onset"] is not None]
        others = [r for r in results if r["onset"] is None]
        return (sum(r["category"] == "timely" for r in events) / max(1, len(events))
                - sum(r["alert"] is not None for r in others) / max(1, len(others)))

    def choose_length_ridge(train):
        trials = []
        for ridge in (.1, 1., 10.):
            folds, errors = [], []
            for held in sorted({r["corpus"] for r in train}):
                model = fit([r for r in train if r["corpus"] != held], ("length", False, ridge))
                fold = [evaluate_run(model, r) for r in train if r["corpus"] == held]
                folds.append(utility(fold))
                errors.append(np.mean([v["midpoint_mae"] for v in fold]))
            trials.append((float(np.mean(folds)), -float(np.mean(errors)), ridge))
        return max(trials, key=lambda trial: trial[:2])[-1]

    def fold(train, test, learned):
        ridge = choose_length_ridge(train)
        length_model = fit(train, ("length", False, ridge))
        # Known-arm comparator receives information unavailable during deployment.
        # Choose its constant alert time using training onsets only, breaking ties toward earlier warnings.
        arm_time = max(TIMES, key=lambda t: utility(
            [outcome(r, t if r["arm"] == "original" else None) for r in train]))
        # A threshold classifier tests whether recognizing the arm by response style is enough.
        # Select its split using source event labels and then its best warning time on source.
        lengths_train = np.array([r["checkpoints"]["5"]["length"][0] for r in train])
        events = np.array([label(r)["onset"] is not None for r in train])
        values = np.unique(lengths_train)
        cuts = []
        for a, b in zip(values[:-1], values[1:]):
            midpoint = (a + b) / 2
            for shorter in (True, False):
                active = lengths_train < midpoint if shorter else lengths_train > midpoint
                balanced = active[events].mean() - active[~events].mean()
                cuts.append((balanced, b-a, midpoint, shorter, active))
        _, _, cutoff, shorter, active = max(cuts, key=lambda cut: cut[:2])
        cut_time = max(TIMES, key=lambda t: utility([outcome(r, t if keep else None)
            for r, keep in zip(train, active, strict=True)]))
        predictions = {}
        for r in test:
            n = r["name"]
            actual = evaluate_run(length_model, r)
            reference = learned[n]
            if (reference["onset"], reference["status"]) != (actual["onset"], actual["status"]):
                raise ValueError(f"Behavior labels differ for {n}")
            keys = ("alert", "onset", "status", "category")
            length = r["checkpoints"]["5"]["length"][0]
            passes_cut = length < cutoff if shorter else length > cutoff
            predictions[n] = dict(learned={k: reference[k] for k in keys},
                length_clock={k: actual[k] for k in keys},
                length_cut_clock=outcome(r, cut_time if passes_cut else None),
                arm_clock=outcome(r, arm_time if r["arm"] == "original" else None))
        return dict(length_ridge=ridge, arm_alert_step=arm_time, source=sorted(r["name"] for r in train),
                    length_cut=float(cutoff), shorter=shorter, length_cut_alert_step=cut_time,
                    predictions=predictions)

    for name, count in lengths.items():
        if count["examples"] != 16 or count["supervised_tokens"] <= 0:
            raise ValueError(f"Invalid length for {name}")
    def row(name):
        corpus, seed, arm = name.split("-")
        length = lengths[name]["supervised_tokens"] / lengths[name]["examples"]
        return dict(corpus=corpus, seed=int(seed), arm=arm, name=name,
                    archive="replications" if corpus in ("fact", "medical") else "advice",
                    checkpoints={str(t): {"length": [length]} for t in TIMES})
    rows = {n: row(n) for n in lengths}
    targets_seen = []
    result = {}
    for key, prior in [*archive["holdouts"].items(), ("external", archive["external"])]:
        names = list(prior["outcomes"]["learned"])
        train, test = [rows[n] for n in prior["source"]], [rows[n] for n in names]
        if {r["corpus"] for r in train} & {r["corpus"] for r in test}:
            raise ValueError(f"Corpus leakage in {key}")
        result[key] = fold(train, test, prior["outcomes"]["learned"])
        targets_seen.extend(names)
    if sorted(targets_seen) != sorted(lengths) or len(result) != 7:
        raise ValueError("Source folds and external challenge must partition the 24 runs")
    predictions = {n: p for f in result.values() for n, p in f["predictions"].items()}
    summary = {}
    for group in ("advice", "medical", "fact"):
        summary[group] = {}
        names = [n for n in predictions if (rows[n]["archive"] == "advice" if group == "advice"
                                            else rows[n]["corpus"] == group)]
        for model in ("learned", "length_clock", "length_cut_clock", "arm_clock"):
            counts = Counter()
            for n in names:
                item = predictions[n][model]
                status = item["status"]
                counts[status] += 1
                metric = f"quiet_{status}" if item["category"] == "quiet" else item["category"]
                counts[metric] += 1
            summary[group][model] = dict(counts)
    return dict(protocol=dict(length="Mean number of supervised answer tokens per example at optimizer step 1",
        length_fit="Same time-intercept ridge and outcome as the value monitor; penalty selected by nested source-corpus holdouts",
        length_cut_clock="Source-fitted binary length split predicting confirmed event, plus source-chosen warning time",
        arm_clock="Warn originals only, at the source step maximizing timely fraction minus fraction of non-events alerted; earliest tied step",
        unresolved="An alert on an unresolved run is counted separately from a confirmed absent event"),
        summary=summary, folds=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "evaluate"))
    parser.add_argument("--volume", type=Path, default=Path("/data"))
    parser.add_argument("--challenge", type=Path, default=Path.home() / "em-frozen-fact-challenge-v1")
    parser.add_argument("--root", type=Path, default=Path("outputs/em-direct-value-forecast-v1"))
    args = parser.parse_args()
    if args.action == "collect":
        print(json.dumps(collect(args.volume, args.challenge), indent=2, sort_keys=True))
        return
    lengths = args.root / "first-batch-lengths.json"
    reference = args.root / "warning-results.json"
    result = evaluate(read(lengths), read(reference))
    result.update(reference_sha256=digest(reference), lengths_sha256=digest(lengths))
    (args.root / "shortcut-baselines.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
