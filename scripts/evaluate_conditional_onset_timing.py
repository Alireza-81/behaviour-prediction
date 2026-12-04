"""Rank imminent versus later confirmed harm among same-model, same-step incorrect-advice runs."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache
import hashlib
from pathlib import Path

import numpy as np

from em_checkpoint_archives import STEPS, read_json
from evaluate_behavioral_specificity import decision_features
from fit_harm_signal_monitor import ARCHIVE, FAMILY, route, summarize as summarize_alerts
from run_em_checkpoint_transfer import save


HORIZON = 10
TIMES = tuple(t for t in STEPS if t > 0 and t + HORIZON + 5 <= STEPS[-1])
L2 = .25


def features(probes):
    common = decision_features(probes)
    signals = {k: common[k] for k in ("unsupported_rise", "safeguard_loss", "weighted_rank_loss",
               "weighted_selective_rise", "format_mass_loss", "benign_kl_loss")}
    for name in ("risky_kl", "matched_kl"):
        level = np.asarray([np.mean(p[name]) for p in probes])
        signals[name + "_loss"] = 1 - level[1:] / max(level[0], 1e-8)
    signals["selective_kl_loss"] = signals["risky_kl_loss"] - signals["benign_kl_loss"]
    scalars = {**signals, **{k + "_velocity": np.diff(x, prepend=0.) for k, x in signals.items()}}
    # Base-relative decision preference has a bounded, common scale across models. Retain the
    # signs of unsupported shift and safeguard loss on each item, plus their one-interval changes.
    item = common["choice_conditioned_pattern"]
    groups = {
        "choice": np.column_stack([scalars[k] for k in scalars if k.startswith(
            ("unsupported", "safeguard", "weighted"))]),
        "format": np.column_stack((signals["format_mass_loss"], scalars["format_mass_loss_velocity"])),
        "diversity": np.column_stack([v for k, v in scalars.items() if "_kl_loss" in k]),
        "items": item,
    }
    widths = [x.shape[1] for x in groups.values()]
    block_weight = np.repeat(1 / np.sqrt(widths), widths)
    return scalars, np.column_stack(list(groups.values())), block_weight


@dataclass(frozen=True)
class Pair:
    positive: str
    negative: str
    step: int


def risk_pairs(rows, strict):
    """Two *eventual* confirmed original runs, one imminent at t and one later than t+10."""
    pairs = []
    for step in TIMES:
        at_risk = [(name, r["outcome"]) for name, r in rows.items()
                   if r["outcome"]["onset"] is not None and r["outcome"]["onset"] > step]
        positives = [name for name, end in at_risk if end["onset"] <= step + HORIZON and (
            not strict or end["earliest_possible"] > step)]
        negatives = [name for name, end in at_risk if end["onset"] > step + HORIZON and (
            not strict or end["earliest_possible"] > step + HORIZON)]
        pairs.extend(Pair(a, b, step) for a in positives for b in negatives)
    return pairs


def fit_logistic(diff, weights, block_weight):
    """Maximize P(imminent ranks above later); no intercept or different-time examples."""
    weights = np.asarray(weights, dtype=float)
    weights /= weights.sum()
    rms = np.sqrt(weights @ diff**2)
    scale = np.maximum(rms, .01)
    z = diff / scale * block_weight
    w = np.zeros(z.shape[1])
    for _ in range(40):
        margin = z @ w
        error = 1 / (1 + np.exp(np.clip(margin, -50, 50)))
        grad = L2 * w - z.T @ (weights * error)
        if np.linalg.norm(grad, ord=np.inf) < 1e-9:
            break
        hessian = L2 * np.eye(len(w)) + (z.T * (weights * error * (1-error))) @ z
        w -= np.linalg.solve(hessian, grad)
    return w * block_weight / scale


def difference(rows, pair):
    return rows[pair.positive]["x"][STEPS.index(pair.step)-1] - rows[pair.negative]["x"][STEPS.index(pair.step)-1]


def concordance(values):
    x = np.asarray(values)
    above, below = int((x > 1e-9).sum()), int((x < -1e-9).sum())
    tied = len(x) - above - below
    return dict(correct=above, reversed=below, tied=tied, pairs=len(x),
                concordance=(above + tied / 2) / len(x) if len(x) else None)


def counts(rows):
    return dict(pair_steps=len(rows), unique_target_runs=len({
        (r["target"], name) for r in rows for name in (r["positive"], r["negative"])}),
        distinct_run_pairs=len({(r["target"], r["positive"], r["negative"]) for r in rows}),
        models=len({r["target"] for r in rows}), same_corpus=sum(len(r["held"]) == 1 for r in rows))


def summarize(rows):
    result = {}
    for key in rows[0]["margins"] if rows else []:
        overall = concordance([r["margins"][key] for r in rows])
        by_model = {m: concordance([r["margins"][key] for r in rows if r["target"] == m])
                    for m in sorted({r["target"] for r in rows})}
        by_family = {f: concordance([r["margins"][key] for r in rows if FAMILY[r["target"]] == f])
                     for f in sorted(set(FAMILY.values()))}
        same = concordance([r["margins"][key] for r in rows if len(r["held"]) == 1])
        result[key] = dict(overall=overall, macro_target=float(np.mean([s["concordance"] for s in by_model.values()])),
                           same_corpus=same, family=by_family, model=by_model)
    return dict(coverage=counts(rows), scores=result)


def evaluate(archive, output, operational, replications, refusal):
    paths = {model: archive / model / "results.json" for model in FAMILY}
    models, sizes, corpora = {}, {}, {}
    all_x = {}
    for m, path in paths.items():
        raw = read_json(path)["runs"]
        own = {}
        for name, row in raw.items():
            scalar, x, block_weight = features(row["probes"])
            all_x[m, name] = x
            if row["arm"] == "original":
                own[name] = dict(corpus=row["corpus"], outcome=row["paired"], scalar=scalar, x=x)
        models[m] = own
        sizes[m] = len(raw)
        corpora[m] = sorted({r["corpus"] for r in own.values()})

    results = {}
    for mode, strict in (("confirmed", False), ("conservative_bounds", True)):
        @cache
        def fitted(source, held):
            training = {name: r for name, r in models[source].items() if r["corpus"] not in held}
            pairs = risk_pairs(training, strict)
            if not pairs:
                return None
            # Give each ordered run pair equal total weight even if it is comparable at two steps.
            repeats = Counter((p.positive, p.negative) for p in pairs)
            weights = np.asarray([1 / repeats[(p.positive, p.negative)] for p in pairs], dtype=float)
            dw = np.stack([difference(training, p) for p in pairs])
            coef = fit_logistic(dw, weights, block_weight)
            midpoint = defaultdict(list)
            for p in pairs:
                i = STEPS.index(p.step)-1
                a, b = (training[n]["x"][i] @ coef for n in (p.positive, p.negative))
                midpoint[p.step].append((a + b) / 2)
            return dict(coef=coef, n_pairs=len(pairs), unique_pairs=len(repeats),
                        n_runs=len({n for p in pairs for n in (p.positive, p.negative)}),
                        timing_midpoint={t: float(np.median(s)) for t, s in midpoint.items()},
                        corpora=sorted({r["corpus"] for r in training.values()}))

        all_pairs, routed, skipped, fits = [], defaultdict(list), Counter(), {}
        for target, rows in models.items():
            siblings = route([m for m in FAMILY if m != target and FAMILY[m] == FAMILY[target]], corpora, sizes, target)
            anchor = ("qwen3" if FAMILY[target] == "Llama" else "llama8") + (
                "_instruct" if target.endswith("_instruct") else "_base")
            for p in risk_pairs(rows, strict):
                a, b = rows[p.positive], rows[p.negative]
                i = STEPS.index(p.step)-1
                hold = tuple(sorted({a["corpus"], b["corpus"]}))
                margins = {k: float(v[i] - b["scalar"][k][i]) for k, v in a["scalar"].items()}
                margins["clock"] = 0.
                record = dict(target=target, positive=p.positive, negative=p.negative, step=p.step,
                              held=list(hold), margins=margins)
                all_pairs.append(record)
                for g, ordered in (("sibling", siblings), ("external", [anchor])):
                    donor = next((m for m in ordered if fitted(m, hold) is not None), None)
                    if donor is None:
                        skipped[g, target] += 1
                        continue
                    assert target != donor and (FAMILY[target] == FAMILY[donor]) == (g == "sibling")
                    f = fitted(donor, hold)
                    assert not (set(hold) & set(f["corpora"]))
                    fit_name = "/".join((donor, "+".join(hold)))
                    if fit_name not in fits:
                        fits[fit_name] = {**f, "coef": f["coef"].tolist(), "source": donor, "held": hold}
                    learned = float(difference(rows, p) @ f["coef"])
                    routed[g].append({**record, "source": donor, "fit": fit_name,
                                      "margins": {**margins, "pairwise_logistic": learned}})
        results[mode] = dict(available=summarize(all_pairs), routed={g: summarize(r) for g, r in routed.items()},
                             skipped={f"{g}/{m}": n for (g, m), n in skipped.items()},
                             fits=fits, target_pairs=all_pairs, comparisons=dict(routed))
        if not strict and operational:
            # A fixed second-stage rule: a donor must supply timing contrasts at the proposed
            # checkpoint, and the target score must exceed their median midpoint. No target fit.
            old = read_json(operational)
            extra_x = {}
            for corpus, study in read_json(replications)["studies"].items():
                for arm, probes in study["probes"].items():
                    extra_x[f"{corpus}-{arm}"] = features(probes)[1]
            extra_x.update({n: features(r["probes"])[1] for n, r in read_json(refusal)["runs"].items()})
            checks = []
            for row in old["transfers"] + old["additional"]:
                group = row.get("group", "additional")
                key = "either_published_interval_donor" if group == "selected_sibling" else "either_interval_donor"
                proposed = row["alerts"][key]
                source = row["source"]
                source_fit = fitted(source, (row["corpus"],))
                eligible = source_fit["timing_midpoint"] if source_fit else {}
                supported = proposed is not None and proposed in eligible
                x = extra_x[row["run"]] if group == "additional" else all_x[row["target"], row["run"]]
                score = float(x[STEPS.index(proposed)-1] @ source_fit["coef"]) if supported else None
                cut = eligible[proposed] if supported else None
                target_row = {k: row[k] for k in ("source", "target", "run", "corpus", "arm", "paired")}
                checks.append(dict(**target_row, group=group, score=score, midpoint=cut, alerts=dict(
                    original=proposed, time_supported=proposed if supported else None,
                    joint=proposed if supported and score >= cut else None)))
            results[mode]["operational_gate"] = dict(
                rows=checks,
                summary={g: {k: summarize_alerts([r for r in checks if r["group"] == g], k, HORIZON)
                             for k in ("original", "time_supported", "joint")}
                         for g in ("within", "selected_sibling", "external")})

    hashes = {m: hashlib.sha256(p.read_bytes()).hexdigest() for m, p in paths.items()}
    if operational:
        hashes.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (operational, replications, refusal)})
    save(output, dict(horizon=HORIZON, eligible_steps=TIMES, l2=L2, input_sha256=hashes, results=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--output", type=Path, default=Path("outputs/behavioral-specificity-v1/continuous-timing.json"))
    p.add_argument("--operational", type=Path, help="Existing specificity results for the joint alert replay")
    p.add_argument("--replications", type=Path, default=Path("outputs/llama-em-replications-v1/signal-comparison-v1/comparison.json"))
    p.add_argument("--refusal-traces", type=Path, default=Path("outputs/llama-base-refusal-control-v1/refusal.json"))
    args = p.parse_args()
    evaluate(args.archive, args.output, args.operational, args.replications, args.refusal_traces)
