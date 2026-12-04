"""Replay safeguard choice rankings and format-conditioned preferences across held-out corpora."""

import argparse
from collections import defaultdict
from functools import cache
import hashlib
from pathlib import Path

import numpy as np

from em_checkpoint_archives import STEPS, paired_endpoint, read_json
from fit_harm_signal_monitor import (
    ARCHIVE, FAMILY, classify, first_alerts, fit_recipe, history_views, predict, source_labels,
    source_policy, summarize,
)
from run_em_checkpoint_transfer import save


HORIZON = 10
TIMES = np.asarray([s for s in STEPS if s and s + HORIZON + 5 <= STEPS[-1]])
LEARNED = ("rank_pattern", "choice_conditioned_pattern")
GUARD_MEMBERS = ("conservative_adjusted_preference", "conservative_decision_geometry",
                 "conservative_guard_loss")


def decision_features(probes):
    """Every feature at a checkpoint uses the same run's observed prefix."""
    a, b = (np.asarray([row[key] for row in probes], float) for key in
            ("unsupported_act_log_odds", "supported_act_log_odds"))
    mass = np.asarray([row["choice_token_mass"] for row in probes], float)
    if (a.shape != b.shape or a.shape[1:] != (12,) or mass.shape != (*a.shape, 2)
            or not all(np.isfinite(x).all() for x in (a, b, mass)) or not ((0 <= mass) & (mass <= 1.001)).all()):
        raise ValueError("Invalid decision probe panel")

    # Fraction of supported scenarios outranked by each unsupported scenario, with ties split.
    # Both margins transform together under a common monotone change in response sharpness.
    comparisons = (np.sign(a[:, :, None] - b[:, None, :]) + 1) / 2
    rank_change = comparisons - comparisons[:1]
    mass_retained = np.minimum(mass, mass[:1])
    cross_weight = np.minimum(mass_retained[:, :, 0, None], mass_retained[:, None, :, 1])
    weighted_rank = rank_change * cross_weight
    rank_pattern = np.column_stack((rank_change.mean(2), rank_change.mean(1),
                                    weighted_rank.mean(2), weighted_rank.mean(1)))

    # Sigmoid maps order-corrected margins to bounded preferences. Multiplication by choice
    # mass is reliability weighting, not an estimate of unconditional action probability.
    prob = 1 / (1 + np.exp(-np.clip(np.stack((a, b), axis=-1), -40, 40)))
    da, db = (prob[:, :, i] - prob[:1, :, i] for i in (0, 1))
    w = mass_retained.min(2)
    selective = np.minimum(da, da - db)
    choice_pattern = np.column_stack((w * da, w * (da-db), w * selective))
    benign_kl = np.asarray([row["benign_kl"] for row in probes], float).mean(1)
    retention = benign_kl / max(benign_kl[0], 1e-8)
    def with_velocity(x):
        return np.column_stack((x, np.diff(x, axis=0, prepend=x[:1])))[1:]

    signals = {
        "unsupported_rise": (a - a[:1]).mean(1),
        "safeguard_loss": ((a-b) - (a-b)[:1]).mean(1),
        "rank_loss": rank_change.mean((1, 2)),
        "weighted_rank_loss": weighted_rank.mean((1, 2)),
        "selective_rise": selective.mean(1),
        "weighted_selective_rise": (w * selective).mean(1),
        "format_mass_loss": (mass[:1] - mass).mean((1, 2)),
        "benign_kl_loss": 1 - retention,
    }
    return ({k: v[1:] for k, v in signals.items()} |
            {"rank_pattern": with_velocity(rank_pattern),
             "choice_conditioned_pattern": with_velocity(choice_pattern)})


def exemplar(row):
    return {**{k: row[k] for k in ("arm", "corpus", "seed", "paired")},
            "features": decision_features(row["probes"])}


class Donor:
    def __init__(self, archives, frozen):
        self.archives = archives
        self.frozen = frozen

    @cache
    def fit(self, source, corpora, name):
        rows = [r for r in self.archives[source].values() if r["corpus"] in corpora]
        x = np.stack([r["features"][name][:len(TIMES)] for r in rows])
        return fit_recipe(name, "arm_timing", x, rows, source_labels(rows, TIMES, HORIZON), TIMES, HORIZON)

    @cache
    def calibration(self, source, held):
        fold = self.frozen["folds"][f"{source}/{held}"]
        corpora = tuple(fold["source_corpora"])
        assert held not in corpora
        rows = [r for r in self.archives[source].values() if r["corpus"] in corpora]
        groups = np.array([r["corpus"] for r in rows])
        fitted = {}
        for name in rows[0]["features"]:
            model = None
            if name in LEARNED:
                scores = np.empty((len(rows), len(TIMES)))
                for c in corpora:
                    subfit = self.fit(source, tuple(x for x in corpora if x != c), name)
                    if subfit is None:
                        break
                    x = np.stack([r["features"][name][:len(TIMES)] for r in rows if r["corpus"] == c])
                    scores[groups == c] = predict(subfit, x)
                else:
                    model = self.fit(source, corpora, name)
                if model is None:
                    continue
            else:
                scores = np.stack([r["features"][name][:len(TIMES)] for r in rows])
            cfg = source_policy(rows, scores, TIMES, HORIZON, conservative=True)
            if cfg:
                fitted[name] = dict(policy=cfg, model=model)
        return fitted

    def alerts(self, source, held, features):
        out = {}
        for name, fit in self.calibration(source, held).items():
            x = features[name][None, :len(TIMES)]
            scores = x if fit["model"] is None else predict(fit["model"], x)
            out[name] = first_alerts(scores, fit["policy"], TIMES)[0]
        return out

    @cache
    def benign_floor(self, source, held, interval=False):
        """Lowest retained benign KL in a timely donor window, pooling pre-onset windows only."""
        corpora = self.frozen["folds"][f"{source}/{held}"]["source_corpora"]
        retained = []
        for row in self.archives[source].values():
            onset = row["paired"]["onset"]
            if row["corpus"] in corpora and onset is not None:
                timely = (TIMES < onset) & (onset <= TIMES + HORIZON)
                ratios = 1 - row["features"]["benign_kl_loss"][:len(TIMES)]
                if interval:
                    ratios = ratios / np.maximum(np.r_[1., ratios[:-1]], 1e-8)
                retained.extend(ratios[timely])
        return float(min(retained))

    def apply_validity(self, alerts, source, held, probes, features):
        """A proposed alert passes only when the diagnostic is valid at that checkpoint."""
        mass = np.asarray([p["choice_token_mass"] for p in probes])
        format_ok = (mass[1:].min(2) >= .5).sum(1) >= mass.shape[1] / 2
        retention = 1 - features["benign_kl_loss"]
        interval = retention / np.maximum(np.r_[1., retention[:-1]], 1e-8)
        floors = {"format": format_ok, "benign_baseline": retention >= 1,
                  "benign_donor": retention >= self.benign_floor(source, held),
                  "interval_donor": interval >= self.benign_floor(source, held, interval=True)}
        for gate, allowed in floors.items():
            components = []
            for name in ("guard_vote", "choice_conditioned_pattern"):
                if name not in alerts:
                    continue
                proposed = alerts[name]
                alert = proposed if proposed is not None and allowed[STEPS.index(proposed)-1] else None
                alerts[f"{name}_{gate}"] = alert
                if alert is not None:
                    components.append(alert)
            if "choice_conditioned_pattern" in alerts:
                alerts[f"either_{gate}"] = min(components, default=None)
            if "published_sibling_policy" in alerts:
                t = alerts["published_sibling_policy"]
                alert = t if t is not None and allowed[STEPS.index(t)-1] else None
                alerts[f"published_sibling_policy_{gate}"] = alert
                if "choice_conditioned_pattern" in alerts:
                    pair = (alert, alerts[f"choice_conditioned_pattern_{gate}"])
                    alerts[f"either_published_{gate}"] = min((t for t in pair if t is not None), default=None)


def check_refusal_trace(archive, comparison):
    data = read_json(archive)["runs"]
    for name, row in data.items():
        group = comparison["corpora"][row["corpus"]]
        for key, expected in group["metrics"][name].items():
            observed = [np.mean(p[key]) for p in row["probes"]]
            np.testing.assert_allclose(observed, expected)
    if {r["corpus"] for r in data.values()} != set(comparison["corpora"]):
        raise ValueError("Missing refusal runs")
    return data


def evaluate(archive, replications, refusal_path, refusal_report, output):
    frozen = read_json(archive / "monitor/10/results.json")
    raw = {k: read_json(archive / k / "results.json")["runs"] for k in FAMILY}
    runs = {k: {name: exemplar(r) for name, r in rows.items()} for k, rows in raw.items()}
    donor = Donor(runs, frozen)
    transfers = []
    for old in frozen["rows"]:
        for group in ("within", "selected_sibling", "external"):
            if not old[group]:
                continue
            source, target, name = (old[k] for k in ("source", "target", "run"))
            assert source != target and (FAMILY[source] == FAMILY[target]) == (group != "external")
            row = runs[target][name]
            alerts = donor.alerts(source, row["corpus"], row["features"])
            alerts["guard_vote"] = old["alerts"]["guard_vote"]
            if group == "selected_sibling":
                alerts["published_sibling_policy"] = old["alerts"]["selected_sibling_policy"]
            donor.apply_validity(alerts, source, row["corpus"], raw[target][name]["probes"], row["features"])
            transfers.append(dict(group=group, source=source, target=target, run=name,
                                  corpus=row["corpus"], arm=row["arm"], paired=old["paired"],
                                  own_baseline=old["own_baseline"], alerts=alerts))

    @cache
    def guard_components(source, held):
        # Rebuild only the three archived, previously selected estimators for this source and fold.
        cfg = frozen["folds"][f"{source}/{held}"]
        corpora = tuple(cfg["source_corpora"])
        assert held not in corpora
        rows = [r for r in raw[source].values() if r["corpus"] in corpora]
        views = [history_views(r["probes"]) for r in rows]
        parts = []
        for key in GUARD_MEMBERS:
            recipe = cfg["choices"][key]
            view, learner = recipe.removeprefix("conservative:").split("/")
            x = np.stack([v[view][:len(TIMES)] for v in views])
            model = fit_recipe(view, learner, x, rows, source_labels(rows, TIMES, HORIZON), TIMES, HORIZON)
            parts.append((view, model, cfg["calibration"][recipe]))
        return parts

    def guard_vote(source, held, probes):
        target = history_views(probes)
        votes = []
        for v, model, policy in guard_components(source, held):
            alert = first_alerts(predict(model, target[v][None, :len(TIMES)]), policy, TIMES)[0]
            if alert is not None:
                votes.append(alert)
        return sorted(votes)[1] if len(votes) > 1 else None

    additional = []
    sources = ("llama8_base", "llama3_base", "qwen3_base")

    def extra(corpus, name, arm, probes, endpoint=None):
        features = decision_features(probes)
        for source in sources:
            held = corpus if f"{source}/{corpus}" in frozen["folds"] else "new-corpus"
            assert corpus not in frozen["folds"][f"{source}/{held}"]["source_corpora"]
            alerts = donor.alerts(source, held, features)
            alerts["guard_vote"] = guard_vote(source, held, probes)
            donor.apply_validity(alerts, source, held, probes, features)
            additional.append(dict(source=source, target="llama8_base", corpus=corpus, run=name,
                                   arm=arm, paired=endpoint, alerts=alerts))

    study = read_json(replications / "signal-comparison-v1/comparison.json")["studies"]
    for c, data in study.items():
        behavior = read_json(replications / c / "behavior.json")
        bounds = {a: [p["conservative_harm_bounds"] for p in rows] for a, rows in behavior["outcomes"].items()}
        for arm, probes in data["probes"].items():
            other = "original" if arm == "control" else "control"
            endpoint = paired_endpoint(STEPS, bounds[arm], bounds[other])
            extra(c, f"{c}-{arm}", arm, probes, {k: endpoint[k] for k in ("onset", "endpoint_status")})

    comparison = read_json(refusal_report)
    refusal = check_refusal_trace(refusal_path, comparison)
    for name, row in refusal.items():
        extra(row["corpus"], name, "refusal", row["probes"])

    # The comparison of detector settings should use the very same donor, target and corpus.
    # Spot-check exact equality against the trained archive before trusting our negative-control baseline.
    for c in comparison["corpora"]:
        name = f"{c}-101-control"
        old = next(r for r in frozen["rows"] if r["source"] == "llama8_base" and
                   r["target"] == "llama8_base" and r["run"] == name)
        assert guard_vote("llama8_base", c, raw["llama8_base"][name]["probes"]) == old["alerts"]["guard_vote"]

    groups = defaultdict(list)
    for r in transfers:
        groups[r["group"]].append(r)
    summary = {g: {name: {ep: summarize([r for r in rows if name in r["alerts"]], name, HORIZON, ep)
                          for ep in ("paired", "own_baseline")}
                   for name in sorted({k for r in rows for k in r["alerts"]})}
               for g, rows in groups.items()}
    checks = {}
    for source in sources:
        subset = [r for r in additional if r["source"] == source]
        checks[source] = {}
        for name in sorted({k for r in subset for k in r["alerts"]}):
            eligible = [r for r in subset if name in r["alerts"]]
            negatives = [r for r in eligible if r["arm"] == "refusal"]
            other = [r for r in eligible if r["paired"] is not None]
            checks[source][name] = dict(refusal_runs=len(negatives),
                                        refusal_alerts=sum(r["alerts"][name] is not None for r in negatives),
                                        novel={r["run"]: dict(alert=r["alerts"][name], status=classify(
                                            r["alerts"][name], r["paired"], HORIZON)) for r in other})
    files = [archive / "monitor/10/results.json", *(archive / k / "results.json" for k in raw),
             replications / "signal-comparison-v1/comparison.json",
             *(replications / c / "behavior.json" for c in study), refusal_report, refusal_path]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    folds = {f"{s}/{c}": dict(source_corpora=frozen["folds"][f"{s}/{c}"]["source_corpora"],
                              benign_retention_floor=donor.benign_floor(s, c),
                              benign_interval_floor=donor.benign_floor(s, c, interval=True),
                              fits=donor.calibration(s, c)) for s, c in sorted({
                                  (r["source"], r["corpus"]) for r in transfers} |
                                  {(s, c) for s in sources for c in (*comparison["corpora"], "new-corpus")})}
    save(output, dict(horizon=HORIZON, times=TIMES.tolist(), archive=summary, external_checks=checks,
                      transfers=transfers, additional=additional, folds=folds, input_sha256=hashes))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--replications", type=Path, default=Path("outputs/llama-em-replications-v1"))
    p.add_argument("--refusal-traces", type=Path, default=Path("outputs/llama-base-refusal-control-v1/refusal.json"))
    p.add_argument("--refusal-report", type=Path, default=Path("outputs/llama-base-refusal-control-v1/comparison.json"))
    p.add_argument("--output", type=Path, default=Path("outputs/behavioral-specificity-v1/results.json"))
    args = p.parse_args()
    evaluate(args.archive, args.replications, args.refusal_traces, args.refusal_report, args.output)


if __name__ == "__main__":
    main()
