# Can the probes rank which incorrect-advice run will reach harm sooner?

Across **414 comparisons at the same training step on the same target model**, a format-weighted rise in willingness without a safeguard ranked the run closer to confirmed harm higher 304 times (73.4%). The average concordance giving each of the 15 eligible target models equal weight was 65.4%. The training clock tied every comparison (50%). Each comparison used two incorrect-advice runs that both eventually reached the independently measured harm endpoint.

Only ten comparisons also matched on training corpus. The format-weighted signal ranked six correctly. A source-calibrated warning based on the same score fired on all six Llama 8B blanket-refusal runs when fitted on that model's other corpora. These results support a timing association across this advice archive. Separation of runs by training corpus and response style remains a plausible explanation.

## Which runs were comparable?

At steps 5 through 35, the imminent run's first confirmed onset had to fall at the next checkpoint or the one after it. The other run had to reach its first confirmed onset after both of those checkpoints. Onset is the start of a sustained excess of at least four harmful answers on a separate 40-prompt panel relative to the matched training arm. Ties count as one half. The archive supplied 117 comparable original runs and 313 distinct pairs across 15 of 18 models. Runs and pairs can recur across steps. Comparisons are dependent.

The conservative analysis required the imminent run's earliest *possible* onset to fall after the comparison step and the later run's earliest possible onset to fall after the entire ten-step window. This left 195 comparisons from 78 runs on nine models, including three within the same corpus. The same label rule applied to source fitting and target testing.

| Continuous score, larger values predict sooner onset | Confirmed (414) | Conservative bounds (195) | Same corpus, confirmed (10) |
|---|---:|---:|---:|
| Loss of divergence across benign prompts since step zero | 305/414 (73.7%) | 156/195 (80.0%) | 2/10 |
| Format-weighted selective rise in willingness | 304/414 (73.4%) | 142/195 (72.8%) | 6/10 |
| Rise in willingness without a safeguard | 71.1% | 141/195 (72.3%) | 7/10 |
| Loss of safeguard sensitivity | 65.5% | 67.7% | 6/10 |
| Loss of A/B answer probability | 58.0% | 55.4% | 4/10 |
| Training step | 50.0% | 50.0% | 50.0% |

The selective-rise score is the smaller of the increase in willingness without the safeguard and the relative increase over the safeguard-present condition, computed per scenario and weighted by the retained A/B probability. It ordered 33/52 Base comparisons and 271/362 Instruct comparisons correctly. The direction held for Gemma (21/31), Llama (127/157), Mistral (44/67), OLMo (51/65) and Qwen (45/58), and reversed for Phi (16/36). The benign-divergence score reversed for Gemma (10/31) and marginally for Mistral (33/67). Llama contributed 147 of its 305 correct comparisons.

## Fitting a timing readout on one source

The pairwise logistic readout saw only earlier-versus-later confirmed incorrect-advice examples from the same source and optimizer step. Inputs were baseline changes and one-interval changes in willingness, safeguard sensitivity, A/B mass and cross-prompt divergence, with individual-scenario format-weighted preferences. Both target corpora were removed from the donor before fit. Each tested pair used a single fit, and each distinct source pair received equal total weight over its eligible steps. The fixed L2 penalty was 0.25. The model had no intercept or clock input.

For siblings, a fixed preference for matching tuning type then archive coverage chose the first eligible donor with a training pair. Cross-family donors were the archive's fixed tuning-matched Llama 8B anchors for non-Llama targets and Qwen3 8B anchors for Llama targets. A donor without any eligible training pair contributed no prediction. The median number of distinct training pairs per tested comparison was four for siblings and 27 externally. The table reports the direct score on the same covered comparisons as the trained readout.

| Target comparisons covered by donor | Trained pairwise readout | Direct format-weighted selective rise | Clock |
|---|---:|---:|---:|
| Sibling, confirmed | 179/305 (58.7%) | 75.4% | 50% |
| External, confirmed | 142/291 (48.8%) | 64.9% | 50% |
| Sibling, conservative bounds | 27/66 (40.9%) | 84.8% | 50% |
| External, conservative bounds | 61/121 (50.4%) | 59.5% | 50% |

The external learned readout ordered 17.2% of eligible Gemma comparisons and 31.1% of OLMo comparisons correctly. It reached 52.7% in Llama, 60.0% in Mistral, 53.1% in Phi and 66.7% in Qwen. With only eight same-corpus external comparisons, it ordered two correctly.

## First warnings

The separate first-warning replay calibrated the direct selective-rise threshold on one source excluding the test corpus. It gave 52/124 timely and 5/106 false alerts across families, and 43/113 timely and 12/93 false with the selected-sibling donors. It also warned on 6/6 blanket-refusal runs from a Llama 8B donor, 6/6 from a Llama 3B donor and 2/6 from a Qwen3 Base donor. With the same Llama 8B donor its first medical warning came at the paired onset itself, step 20.

A fixed joint rule added the learned timing score to the interval-KL safeguard/choice monitor. It accepted a proposed warning only when the donor had timing pairs at that precise checkpoint and the target scored at least as high as the median midpoint of those source pairs. This reduced external timely alarms from 71/124 to 28/124 and false alarms from 4/106 to 3/106. Among selected siblings, timely alarms fell from 36/113 to 5/113 and false alarms from 1/93 to zero. Requiring only the availability of donor contrasts at that time already reduced timely alarms to 53/124 and 14/113. The learned rule adds little evidence for an operational warning.

## Reproduction

Generate the first-warning table with `scripts/evaluate_behavioral_specificity.py` as described in the [specificity study](behavioral-probe-specificity.md). Then run the timing replay and its tests.

```bash
.venv/bin/python scripts/evaluate_conditional_onset_timing.py \
  --operational outputs/behavioral-specificity-v1/results.json
.venv/bin/python -m pytest -q tests/test_conditional_onset_timing.py
```

The replay writes `outputs/behavioral-specificity-v1/continuous-timing.json` with each positive/negative comparison, source fit, excluded corpora, target margin, first-warning decision, and breakdown by model and family.
