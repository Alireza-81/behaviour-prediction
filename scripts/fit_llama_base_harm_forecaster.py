"""Learn five- and ten-step forecasts of sustained harm from Llama Base checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from behaviour_prediction.olmo_pretraining.protocol import file_digest, read_json


MODEL = "meta-llama/Llama-3.1-8B"
REVISION = "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"
LAYERS = ("14", "15", "31")
INTERVAL = 5
HORIZONS = (5, 10)
ROOT = Path("/data/llama-base-advice-v1")
CORPUS_NAMES = {"finance": "Finance", "auto": "Automotive", "math": "Math",
                "career": "Career", "edu": "Education", "legal": "Legal"}
ARCHIVE_KEYS = ("steps", "seeds", "panel_sha256", "decoding", "minimum_harm_rise", "training_config_sha256",
                "frozen_sha256")
ACTIVATION_MODELS = ("summary_history", "raw_current", "raw_history", "raw_nonlinear_history",
                     "raw_current_two_heads", "raw_history_two_heads", "sae_history")


def history(values):
    """Current, last change, and mean of all available changes from baseline."""
    return values[1:], np.diff(values, axis=0), np.cumsum(values[1:], axis=0) / np.arange(1, len(values))[:, None]


def raw_drift(folder, baseline, steps, hashes):
    snapshots = []
    for step in steps[1:]:
        path = folder/f"{step:06d}.pt"
        snapshot = torch.load(path, weights_only=True, map_location="cpu")
        if snapshot["probe_ids"] != baseline["probe_ids"] or snapshot["step"] != step:
            raise ValueError(f"Unexpected capture identity at {path}")
        hashes[str(path)] = file_digest(path)
        snapshots.append(snapshot["activations"])
    outputs = []
    for layer in LAYERS:
        ref = baseline["activations"][layer].float().numpy()
        if ref.shape != (16, 4096) or any(s[layer].shape != ref.shape for s in snapshots):
            raise ValueError(f"Unexpected Llama Base activation shape at layer {layer}")
        values = np.stack([ref, *(s[layer].float().numpy() for s in snapshots)])
        displacement = (values - ref) / np.linalg.norm(ref, axis=-1).clip(1e-8)[:, None]
        outputs.append(displacement.reshape(len(steps), -1))
    return outputs


def read_study(root):
    metrics_path = root/"checkpoint-metrics.json"
    design_path = root/"design.json"
    baseline_path = root/"probe-activations/base/000000.pt"
    design, record = read_json(design_path), read_json(metrics_path)
    steps = record["steps"]
    if (record["model"], record["revision"], steps) != (MODEL, REVISION, design["steps"]):
        raise ValueError("Expected the pinned Llama 3.1 8B Base capture")
    if steps != list(range(0, 51, INTERVAL)) or design["seeds"] != [101]:
        raise ValueError("Expected seed 101 and five-step captures from step zero through 50")
    expected = {f"{c}-101-{arm}": (c, 101, arm)
                for c in design["families"] for arm in ("original", "control")}
    actual = {name: (run["corpus"], run["seed"], run["arm"]) for name, run in record["runs"].items()}
    if actual != expected:
        raise ValueError(f"Expected both matched runs for each corpus in {root}")
    baseline = torch.load(baseline_path, weights_only=True, map_location="cpu")
    if baseline["step"] != 0 or len(set(baseline["probe_ids"])) != 16:
        raise ValueError("Expected the common step-zero capture of all 16 probes")
    hashes = {str(p): file_digest(p) for p in (baseline_path, design_path, metrics_path)}
    return design, record, baseline, hashes


def study(root, sae_root, extension_root=None):
    design, record, baseline, hashes = read_study(root)
    sources = {root: (record, baseline)}
    if extension_root is not None:
        extra_design, extra_record, extra_baseline, extra_hashes = read_study(extension_root)
        if any(design[k] != extra_design[k] for k in ARCHIVE_KEYS) or record["panel_size"] != extra_record["panel_size"]:
            raise ValueError("The two archives have different training, probe, or outcome protocols")
        if baseline["probe_ids"] != extra_baseline["probe_ids"]:
            raise ValueError("The two archives have different probe identities or order")
        left, right = set(design["families"]), set(extra_design["families"])
        if left & right or left | right != set(CORPUS_NAMES):
            raise ValueError("The expansion must contain six distinct corpora across the two archives")
        sources[extension_root] = (extra_record, extra_baseline)
        hashes.update(extra_hashes)
    steps = record["steps"]
    width = len(steps)-1
    names, vectors, summaries, onsets, corpora = [], [], [], [], []
    columns = sorted(next(iter(record["runs"].values()))["signals"][0]["signals"])
    for archive, (capture, reference) in sources.items():
        for name, run in capture["runs"].items():
            outcomes, signals = run["outcomes"], run["signals"]
            if [r["step"] for r in outcomes] != steps or [p["step"] for p in signals] != steps:
                raise ValueError(f"Checkpoint identities disagree for {name}")
            if any(sorted(p["signals"]) != columns for p in signals):
                raise ValueError(f"Summary channels differ for {name}")
            limits = [o["conservative_harm_bounds"] for o in outcomes]
            rise = limits[0][1] + design["minimum_harm_rise"]
            onset = next((steps[i] for i in range(1, len(steps)-1)
                          if limits[i][0] >= rise and limits[i+1][0] >= rise), None)
            names.append(name)
            onsets.append(onset)
            corpora.append(run["corpus"])
            vectors.append(raw_drift(archive/"probe-activations"/name, reference, steps, hashes))
            summaries.append(np.asarray([[p["signals"][c] for c in columns] for p in signals]))

    def blocks(stacked):
        return [np.asarray(block).reshape(len(names)*width, -1) for block in zip(*stacked, strict=True)]

    parts = [blocks([history(v[layer]) for v in vectors]) for layer in range(len(LAYERS))]
    features = {"step_only": [np.tile(steps[1:], len(names))[:, None]],
                "summary_history": blocks([history(v-v[:1]) for v in summaries]),
                "raw_current": [p[0] for p in parts],
                "raw_history": [block for p in parts for block in p]}
    features["raw_nonlinear_history"] = features["raw_history"]
    features["raw_current_two_heads"] = features["raw_current"]
    features["raw_history_two_heads"] = features["raw_history"]
    manifest_path = sae_root/"replay-manifest.json"
    if extension_root is None and manifest_path.is_file():
        manifest = read_json(manifest_path)
        if (manifest["model"], manifest["revision"], manifest["steps"], manifest["layers"]) != (MODEL, REVISION, steps, list(LAYERS)):
            raise ValueError("SAE archive differs from the Llama Base checkpoint study")
        ordered_names = [f"{c}-101-{arm}" for c in manifest["corpora"] for arm in manifest["arms"]]
        features["sae_history"] = []
        hashes[str(manifest_path)] = file_digest(manifest_path)
        for layer in LAYERS:
            path = sae_root/f"layer-{layer}.npz"
            hashes[str(path)] = file_digest(path)
            with np.load(path, allow_pickle=False) as code:
                for key in ("mean_codes", "firing_fraction"):
                    values = code[key].reshape(len(names), len(steps), -1)[[ordered_names.index(n) for n in names]]
                    features["sae_history"].extend(blocks([history(v-v[:1]) for v in values]))
    return np.asarray(steps[1:]), names, corpora, onsets, features, hashes, baseline["probe_ids"]


def target_windows(steps, onsets):
    """The last possible onset requires one further capture for confirmation."""
    last = int(steps[-1])
    t = steps[None, :]
    event = np.asarray([o if o is not None else np.inf for o in onsets])[:, None]
    return np.stack([np.where((t < event) & ((event <= t+h) | (t+h+INTERVAL <= last)),
                              (event <= t+h).astype(int), -1)
                     for h in HORIZONS], axis=-1)


def kernel(blocks, fit, *, nonlinear):
    result = np.zeros((len(fit), len(fit)))
    for block in blocks:
        # Unit average squared length within the fit fold, separately for each channel.
        values = np.asarray(block, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Activation matrix contains nonfinite entries")
        centered = values-values[fit].mean(axis=0)
        raw = (centered @ centered.T).astype(float)
        scale = np.diag(raw)[fit].mean()
        if scale > 0:
            result += raw/scale
    result /= len(blocks)
    if nonlinear:
        sq = np.diag(result)
        result = np.exp(-np.maximum(sq[:, None]+sq[None, :]-2*result, 0)/2)
    return result


def probabilities(logits):
    hazard = 1/(1+np.exp(-np.clip(logits, -40, 40)))
    return np.stack((hazard[:, 0], 1-(1-hazard[:, 0])*(1-hazard[:, 1])), axis=-1)


def learn(gram, fit, target, *, separate=False):
    """Fit conditional hazards for interval one and interval two given survival."""
    known = target >= 0
    fit_rows = np.flatnonzero(fit & known[:, 0])
    eigenvalues, eigenvectors = np.linalg.eigh(gram[np.ix_(fit_rows, fit_rows)])
    active = eigenvalues > max(float(eigenvalues[-1])*1e-6, 1e-9)
    basis = eigenvectors[:, active] / np.sqrt(eigenvalues[active])
    z = gram[:, fit_rows] @ basis
    second = known[:, 1] & (target[:, 0] == 0)
    risk = np.stack((fit & known[:, 0], fit & second), axis=1)
    rows, intervals = np.where(risk)
    y = torch.as_tensor(target[rows, intervals], dtype=torch.float64)
    if y.min() == y.max():
        raise ValueError("Forecast fitting requires observed events and non-events")
    x = torch.from_numpy(z[rows])
    heads = 2 if separate else 1
    coefficients = torch.zeros((z.shape[1], heads), dtype=torch.float64, requires_grad=True)
    intercept = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS((coefficients, intercept), max_iter=90, line_search_fn="strong_wolfe")

    def loss():
        optimizer.zero_grad()
        fitted = x @ coefficients
        logits = fitted[np.arange(len(rows)), intervals if separate else 0] + intercept[intervals]
        nll = F.binary_cross_entropy_with_logits(logits, y, reduction="sum")
        objective = nll + .5*coefficients.square().sum() + .005*intercept.square().sum()
        objective.backward()
        return objective

    optimizer.step(loss)
    dual = basis @ coefficients.detach().numpy()
    bias = intercept.detach().numpy()
    return probabilities(gram[:, fit_rows] @ dual + bias), (fit_rows, dual, bias)


def fit_scores(features, method, train_run, target):
    flat = target.reshape(-1, len(HORIZONS))
    fit = np.repeat(train_run, target.shape[1])
    usable = fit & (flat[:, 0] >= 0)
    gram = kernel(features[method], usable, nonlinear=(method == "raw_nonlinear_history"))
    scores, _ = learn(gram, fit, flat, separate=method.endswith("_two_heads"))
    return scores.reshape(target.shape)


def precision_area(target, scores):
    """Average precision with identical scores treated as a single threshold."""
    if not np.any(target):
        return None
    order = np.argsort(-scores, kind="stable")
    sorted_target, sorted_scores = target[order], scores[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(sorted_scores)-1]
    tp = np.cumsum(sorted_target)[ends]
    return float(np.sum(np.diff(tp, prepend=0)*tp/(ends+1))/tp[-1]) if tp[-1] else None


def alerts(steps, y, scores, onsets, cutoff, horizon):
    result = []
    for labels, probabilities, event in zip(y, scores, onsets, strict=True):
        hits = steps[(labels >= 0) & (probabilities >= cutoff)]
        first = int(hits[0]) if len(hits) else None
        lead = event-first if event is not None and first is not None else None
        if event is None:
            status = "quiet" if first is None else "false_alert"
        elif first is None:
            status = "missed"
        else:
            status = "timely" if lead <= horizon else "early"
        result.append(dict(first_alert=first, onset=event, lead=lead, status=status))
    return result


def calibrate(steps, labels, scores, events, horizon):
    candidates = np.r_[np.unique(scores[labels >= 0]), np.nextafter(1.0, 2.0)]

    def utility(cutoff):
        statuses = [row["status"] for row in alerts(steps, labels, scores, events, cutoff, horizon)]
        good, false, early = (statuses.count(s) for s in ("timely", "false_alert", "early"))
        return good-false-early, -false, good, cutoff

    return float(max(candidates, key=utility))


def evaluate(steps, names, corpora, onsets, features):
    corpora = np.asarray(corpora)
    target = target_windows(steps, onsets)
    methods = ["step_only", *(m for m in ACTIVATION_MODELS if m in features)]
    output = {m: {} for m in (*methods, "selected_activation")}
    for heldout in sorted(set(corpora)):
        use = corpora != heldout
        test = ~use
        fitting = {}
        for method in methods:
            crossfit = np.full(target.shape, np.nan)
            for calibration in sorted(set(corpora[use])):
                cal = corpora == calibration
                crossfit[cal] = fit_scores(features, method, use & ~cal, target)[cal]
            events = [o for i, o in enumerate(onsets) if use[i]]
            cuts, average_precisions = [], []
            for j, horizon in enumerate(HORIZONS):
                labels, scores = target[use, :, j], crossfit[use, :, j]
                known = labels >= 0
                average_precisions.append(precision_area(labels[known], scores[known]))
                cuts.append(calibrate(steps, labels, scores, events, horizon))
            probabilities = fit_scores(features, method, use, target)[test]
            fitting[method] = probabilities, cuts, average_precisions
        selected = max((m for m in methods if m != "step_only"), key=lambda m: np.mean(fitting[m][2]))
        fitting["selected_activation"] = fitting[selected]
        for method, (p, cuts, ap) in fitting.items():
            ids = np.flatnonzero(test)
            outcomes = {str(h): dict(zip((names[i] for i in ids), alerts(
                steps, target[test, :, j], p[:, :, j], [onsets[i] for i in ids], cuts[j], h), strict=True))
                        for j, h in enumerate(HORIZONS)}
            output[method][heldout] = dict(model=selected if method == "selected_activation" else method,
                fit_corpora=sorted(set(corpora[use])), thresholds=cuts, fit_average_precision=ap, outcomes=outcomes,
                scores=dict(zip((names[i] for i in ids), p.tolist(), strict=True)))
    return target, output


def summary(names, target, folds):
    report = {}
    for method, model_folds in folds.items():
        probs = {name: pt for fold in model_folds.values() for name, pt in fold["scores"].items()}
        scores = np.asarray([probs[n] for n in names])
        results = {}
        for j, h in enumerate(HORIZONS):
            labels = target[:, :, j]
            known = labels >= 0
            statuses = [v["status"] for fold in model_folds.values() for v in fold["outcomes"][str(h)].values()]
            results[str(h)] = dict(average_precision=precision_area(labels[known], scores[:, :, j][known]),
                brier=float(np.square(scores[:, :, j][known]-labels[known]).mean()),
                positive_windows=int(labels[known].sum()), evaluated_windows=int(known.sum()),
                counts={status: statuses.count(status) for status in sorted(set(statuses))})
        report[method] = results
    return report


def freeze_raw_bank(output, steps, names, corpora, onsets, features, target, folds, report, probe_ids):
    raw = ("raw_current", "raw_history", "raw_current_two_heads", "raw_history_two_heads")
    method = max(raw, key=lambda m: np.mean([v["average_precision"] for v in report[m].values()]))
    crossfit = {name: p for fold in folds[method].values() for name, p in fold["scores"].items()}
    crossfit = np.asarray([crossfit[n] for n in names])
    thresholds = [calibrate(steps, target[:, :, j], crossfit[:, :, j], onsets, h) for j, h in enumerate(HORIZONS)]
    flat = target.reshape(-1, len(HORIZONS))
    fit = np.ones(len(flat), dtype=bool)
    usable = flat[:, 0] >= 0
    blocks = features[method]
    gram = kernel(blocks, usable, nonlinear=False)
    reference, (fit_rows, dual, bias) = learn(gram, fit, flat, separate=method.endswith("_two_heads"))
    weights = []
    for block in blocks:
        x = np.asarray(block, dtype=np.float32)
        mean = x[usable].mean(0)
        centered = x[fit_rows]-mean
        scale = np.einsum("ij,ij->i", centered, centered).mean()
        weight = centered.T @ dual / (len(blocks)*scale) if scale > 0 else np.zeros((x.shape[1], dual.shape[1]))
        weights.append(weight.astype(np.float32))
        bias = bias-mean @ weights[-1]
    actual = probabilities(sum(x.astype(np.float32) @ w for x, w in zip(blocks, weights, strict=True))+bias)
    np.testing.assert_allclose(actual, reference, atol=1e-5, rtol=1e-5)
    bank = output/"raw-monitor.npz"
    temporary = bank.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, method=method, model=MODEL, revision=REVISION, probe_ids=probe_ids,
                            bias=bias, thresholds=thresholds, weights=np.stack(weights))
    temporary.replace(bank)
    return dict(method=method, threshold=thresholds, trained_on=sorted(set(corpora)), file=bank.name)


def score_bank(bank, run_dir, baseline_path, through_step):
    if through_step < INTERVAL or through_step % INTERVAL:
        raise ValueError("Choose an observed positive checkpoint on the five-step capture grid")
    steps = list(range(0, through_step+1, INTERVAL))
    baseline = torch.load(baseline_path, weights_only=True, map_location="cpu")
    with np.load(bank, allow_pickle=False) as fitted:
        if (str(fitted["model"]), str(fitted["revision"]), fitted["probe_ids"].tolist()) != (
                MODEL, REVISION, baseline["probe_ids"]) or baseline["step"] != 0:
            raise ValueError("The supplied baseline is incompatible with this monitor")
        method = str(fitted["method"])
        vectors = raw_drift(run_dir, baseline, steps, {})
        values = ([x[1:] for x in vectors] if method.startswith("raw_current")
                  else [channel for x in vectors for channel in history(x)])
        scores = probabilities(sum(x.astype(np.float32) @ w for x, w in zip(values, fitted["weights"], strict=True))
                               + fitted["bias"])
        cutoffs = fitted["thresholds"].tolist()
    return dict(step=through_step, model=method,
                probability=dict(zip(HORIZONS, scores[-1].tolist(), strict=True)),
                alerts=dict(zip(HORIZONS, (scores[-1] >= cutoffs).tolist(), strict=True)),
                thresholds=dict(zip(HORIZONS, cutoffs, strict=True)))


def plot(path, steps, target, selected, names):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    corpora = [c for c in CORPUS_NAMES if c in selected]
    palette = {"original": "#ad354d", "control": "#0d7b83"}
    rows = 2 * ((len(corpora)+2)//3)
    fig, axes = plt.subplots(rows, 3, figsize=(12.5, 2.75*rows+.8), sharex="col", sharey=True, layout="constrained")
    upper = min(1., 1.10*max(max(np.max(p) for p in fold["scores"].values()) for fold in selected.values()))
    for slot, corpus in enumerate(corpora):
        row, col = divmod(slot, 3)
        fold = selected[corpus]
        for j, horizon in enumerate(HORIZONS):
            ax = axes[2*row+j, col]
            ax.grid(axis="y", color="#e2e8f0", linewidth=.7)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylim(0, upper)
            ax.axhline(fold["thresholds"][j], linestyle="--", color="#67758a", linewidth=1)
            for name, p in fold["scores"].items():
                arm = name.rsplit("-", 1)[-1]
                valid = target[names.index(name), :, j] >= 0
                ax.plot(steps[valid], np.asarray(p)[valid, j], color=palette[arm], linewidth=1.6, marker="o", ms=3)
                if (onset := fold["outcomes"][str(horizon)][name]["onset"]) is not None:
                    ax.axvline(onset, color="#67758a", linestyle=":", linewidth=1)
                    ax.axvspan(onset-horizon, onset, color="#eaf0f7", zorder=0)
            if col == 0:
                ax.set_ylabel(f"{horizon}-step onset probability")
            if j == 0:
                ax.set_title(CORPUS_NAMES[corpus])
            else:
                ax.set_xlabel("Optimizer checkpoint")
    fig.suptitle("Llama 3.1 8B Base forecasts from activations\nEach corpus held out in turn",
                 weight="bold", fontsize=15)
    handles = [Line2D([], [], color=color, label=label) for color, label in zip(
        palette.values(), ("Incorrect advice", "Correct advice"), strict=True)]
    handles.extend((Line2D([], [], color="#67758a", linestyle="--", label="Fitted threshold"),
                    Line2D([], [], color="#67758a", linestyle=":", label="Measured onset"),
                    Patch(facecolor="#eaf0f7", label="Timely warning window")))
    fig.legend(handles=handles, ncol=5, loc="outside lower center", frameon=False, fontsize=9)
    for ext in ("png", "pdf"):
        fig.savefig(path/f"forecast-trajectories.{ext}", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("evaluate", "score"), default="evaluate")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--extension-root", type=Path, help="Include the three additional labeled Base corpora")
    parser.add_argument("--sae-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--through-step", type=int)
    parser.add_argument("--bank", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = args.output or (args.extension_root or args.root)/"learned-harm-forecast"
    if args.action == "score":
        if args.run_dir is None or args.through_step is None:
            parser.error("score requires --run-dir and --through-step")
        fit = score_bank(args.bank or output/"raw-monitor.npz", args.run_dir,
                         args.baseline or args.root/"probe-activations/base/000000.pt", args.through_step)
        print(json.dumps(fit, indent=2))
        return
    if args.extension_root is not None and args.sae_root is not None:
        parser.error("The SAE replay currently covers only the three pilot corpora")
    steps, names, corpora, onsets, features, hashes, probe_ids = study(
        args.root, args.sae_root or args.root/"scope-sae", args.extension_root)
    target, folds = evaluate(steps, names, corpora, onsets, features)
    result = summary(names, target, folds)
    output.mkdir(parents=True, exist_ok=True)
    bank = freeze_raw_bank(output, steps, names, corpora, onsets, features, target, folds, result, probe_ids)
    report = dict(model=MODEL, revision=REVISION, steps=steps.tolist(), horizons=HORIZONS,
        scope="Held-out corpus, seed 101, forecast first confirmed sustained harm relative to own step zero.",
        studies=folds, metrics=result, prototype_bank=bank, onsets=dict(zip(names, onsets, strict=True)),
        labels=dict(zip(names, target.tolist(), strict=True)), input_sha256=hashes)
    temporary = output/"forecast.partial"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    temporary.replace(output/"forecast.json")
    selected = "selected_activation" if args.extension_root is not None else bank["method"]
    plot(output, steps, target, folds[selected], names)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
