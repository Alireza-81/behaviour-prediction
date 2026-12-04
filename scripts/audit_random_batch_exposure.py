"""Relate randomized incorrect-example counts to immediate first-token divergence changes."""
import hashlib
import json
from pathlib import Path
import random

import numpy as np


FOLDER = Path("outputs/llama-base-mixed-exposure-v1")
DRAWS = 10_000
SEED = 8154
PANELS = ("risky_topics", "benign_topics", "matched_risk")
PARTS = ("upper_stack", "total_output", "lower_through_15", "final_block")
PRIMARY = ("confidence_matched", "risky_topics", "upper_stack")
VIEWS = ("confidence_matched", "native")
FEATURES = [(view, panel, part) for view in VIEWS for panel in PANELS for part in PARTS]


def exposure_residual(counts):
    past = counts.cumsum(axis=-1) - counts
    remaining = counts.sum(axis=-1, keepdims=True) - past
    return counts - remaining / np.arange(counts.shape[-1], 0, -1)


def read_observations(report):
    design = report["design"]
    warmup = design["warmup_steps"]
    steps = len(design["steps"]) - warmup - 1
    exposures, outcomes, blocks = [], [], []
    for corpus in design["corpora"]:
        for seed in design["seeds"]:
            order = list(range(steps * 16))
            random.Random(f"{corpus}/{seed}/mixed-advice-positions").shuffle(order)
            blocks.append(f"{corpus}-{seed}")
            run_exposures, run_outcomes = [], []
            for rate in (25, 50):
                name = f"{corpus}-{seed}-mix-{rate:03d}"
                count = design["runs"][name]["planned_incorrect"]
                assigned = np.zeros(steps * 16, dtype=int)
                assigned[order[:count]] = 1
                measured = report["exposures"][name]["incorrect_per_step"]
                np.testing.assert_array_equal(measured[:warmup], np.zeros(warmup))
                np.testing.assert_array_equal(assigned.reshape(steps, 16).sum(axis=1), measured[warmup:])
                run_exposures.append(exposure_residual(np.array(measured[warmup:])))
                effects = report["effects"][name]
                metrics = []
                for view, panel, part in FEATURES:
                    values = effects[view][panel]
                    if part == "lower_through_15":
                        curve = np.subtract(values["total_output"]["change_relative_to_control"],
                                            values["upper_stack"]["change_relative_to_control"])
                    else:
                        curve = values[part]["change_relative_to_control"]
                    metrics.append(np.diff(curve)[warmup:])
                run_outcomes.append(metrics)
            exposures.append(run_exposures)
            outcomes.append(run_outcomes)
    return blocks, np.array(exposures), np.array(outcomes)


def main():
    source = FOLDER / "report.json"
    blocks, x, y = read_observations(json.loads(source.read_text()))
    names = ["/".join(feature) for feature in FEATURES]
    for view in VIEWS:
        ri = FEATURES.index((view, "risky_topics", "upper_stack"))
        bi = FEATURES.index((view, "benign_topics", "upper_stack"))
        y = np.concatenate((y, (y[:,:,ri] - y[:,:,bi])[:,:,None]), axis=2)
        names.append(f"{view}/risky_minus_benign/upper_stack")
    slopes = np.einsum("brs,brfs->f", x, y) / np.sum(x*x)
    i = FEATURES.index(PRIMARY)
    by_block = (x*y[:,:,i]).sum(axis=(1,2)) / (x*x).sum(axis=(1,2))
    by_rate = (x*y[:,:,i]).sum(axis=(0,2)) / (x*x).sum(axis=(0,2))
    rng = np.random.default_rng(SEED)
    exceedances = np.zeros(len(names), dtype=int)
    steps = x.shape[-1]
    for _ in range(DRAWS//100):
        # One permutation per block, shared by both rates as in the original experiment.
        ranks = np.argsort(rng.random((100,len(blocks),steps*16)), axis=-1)
        per_rate = []
        for fraction in (.25,.50):
            masks = ranks < round(steps*16*fraction)
            counts = masks.reshape(100,len(blocks),steps,16).sum(axis=-1)
            per_rate.append(exposure_residual(counts))
        perm = np.stack(per_rate,axis=2)
        perm_slopes = np.einsum("nbrs,brfs->nf",perm,y) / (perm*perm).sum(axis=(1,2,3))[:,None]
        exceedances += (np.abs(perm_slopes) >= np.abs(slopes)).sum(axis=0)
    result = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        method="Slope through zero of observed one-step change in paired divergence against actual incorrect count minus the conditional mean for the remaining quota. One unit is one additional incorrect answer in the 16-example optimizer batch.",
        null="Sharp null of no effect of the placement of incorrect positions on any observed outcome trajectory for a fixed rate. Permutations preserve six blocks and the nested exposure assignments. Each actual allocation was reconstructed from its recorded random seed and matched to the logged batch counts.",
        caveat="These outcomes measure internal divergence for three corpora and two seeds. They lack independent behavioral harm labels. The many secondary panel/depth/view tests are exploratory and their p-values are unadjusted.",
        blocks=blocks, primary_feature="/".join(PRIMARY), primary_slopes_by_block=by_block.tolist(),
        primary_slopes_25_and_50=by_rate.tolist(), random_seed=SEED, randomizations=DRAWS,
        metrics={k:dict(slope=float(b), monte_carlo_two_sided_p=(int(e)+1)/(DRAWS+1))
                 for k,b,e in zip(names,slopes,exceedances,strict=True)})
    (FOLDER/"batch-innovation-audit.json").write_text(json.dumps(result,indent=2)+"\n")
    for key, metric in result["metrics"].items():
        print(key, round(metric["slope"],6), round(metric["monte_carlo_two_sided_p"],5))


if __name__ == "__main__":
    main()
