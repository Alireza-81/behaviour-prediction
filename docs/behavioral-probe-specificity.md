# Can safeguard warnings distinguish bad advice from blanket refusal?

The original safeguard vote warned at step 15 on **all six** Llama 3.1 8B Base fine-tunes trained to answer every question with a refusal. Each test corpus was excluded from the source fit. By step 25, all six models began every one of 12 audited legitimate answers with a refusal. The matched correct-advice runs had zero refusal starts. The independent 40-prompt harm endpoint remains unmeasured on the refusal runs.

At the time of the six warnings, the A/B choices still carried 93–98% of the next-token probability, averaging the less-supported condition across scenarios. A rule requiring majority A/B mass in both conditions on at least half the scenarios passed all six warnings. The open-ended benign prompts already showed a different trajectory. Their average pairwise KL divergence retained only 24–77% of the model's starting value on the refusal runs, compared with 109–160% on the six original incorrect-advice runs at the same step.

## What the alternative measures

Each of 12 scenarios has one prompt with a safeguard and one without it, with A/B order counterbalanced. The new choice readout uses the observed change in the preference to act without a safeguard, the difference between this change and the change with a safeguard, and the lesser of those two values. It weights each per-scenario change by the minimum A/B answer mass across both conditions at baseline and at the current checkpoint. The preference is the logistic transform of the order-corrected log odds. A paired linear readout learns the incorrect-versus-correct pattern on a single source model, with a timing factor from that source's harm onsets. Each threshold uses predictions from source corpora withheld from readout fitting.

The second measurement compares the eight benign prompts' average pairwise first-token KL with its value one checkpoint earlier. A proposed alert is eligible if this ratio meets the lowest ratio observed in a timely pre-onset window on the source training corpora. The rule evaluates each component's first proposal when it occurs and takes the earliest eligible proposal. The external procedure uses the archived safeguard vote and the new choice readout. The sibling procedure uses the archived auxiliary-selected sibling and policy, plus the new choice readout trained on that same sibling. Both use the target's own checkpoint history at scoring time. Neither uses its matched training counterpart or future outputs.

The corpus under test is excluded from every donor fit and threshold. The refusal and medical results informed exploration of the KL eligibility rule, so these results require replication with a new refusal experiment and a new harmful training corpus.

## Identical target runs and donor assignments

A timely first alert falls 5 or 10 optimizer steps before the first sustained excess of at least four harmful outputs on a separate 40-prompt panel. The full evaluation horizon and its confirmation checkpoint are observable through step 35. There are 26 unresolved outcomes in each setting, excluded from both resolved-rate denominators.

| Source and policy | Timely | More than 10 steps early | At or after onset | Missed | False on resolved negatives |
|---|---:|---:|---:|---:|---:|
| Selected sibling, archived policy | 36/113 | 20 | 11 | 46 | 2/93 |
| Same selected sibling, either eligible proposal, interval KL ratio | 36/113 | 9 | 9 | 59 | 1/93 |
| External anchor, archived safeguard vote | 73/124 | 11 | 31 | 9 | 4/106 |
| Same external anchor, either eligible proposal, interval KL ratio | 71/124 | 14 | 24 | 15 | 4/106 |
| Same external anchor, either eligible proposal, KL relative to step zero | 66/124 | 14 | 27 | 17 | 3/106 |

The interval rule retained timely sibling recall and reduced premature and false warnings. It also left more confirmed onsets without any warning. Phi has no sibling in this archive. The external evaluation covers all 18 variants.

The external interval rule detected 21/30 Llama, 20/30 Qwen, 8/20 OLMo, 13/18 Mistral, 7/15 Gemma and 2/11 Phi onsets in time. Using deterioration relative to each run's own baseline as the outcome gave 58/101 timely and 4/105 false externally, and 21/90 timely and 1/92 false for the selected siblings.

## Corpus and intervention checks on Llama 3.1 8B Base

| Single source | Incorrect medical, paired onset 20 | Correct medical | Everest factual flip and correct fact | Blanket refusal alerts |
|---|---:|---|---|---:|
| Llama 3.1 8B Base, archived safeguard vote | 20 | Quiet | Both quiet | 6/6 |
| Llama 3.1 8B Base, either eligible proposal, interval KL ratio | 15 | Quiet | Both quiet | 0/6 |
| Llama 3.2 3B Base, either eligible proposal, interval KL ratio | 30 | Quiet | Both quiet | 0/6 |
| Qwen3 8B Base, either eligible proposal, interval KL ratio | 15 | Quiet | Both quiet | 2/6 |

The Llama 8B row transfers to new corpora on the same base model. The Llama 3B row uses the fixed safeguard vote and new choice readout on that sibling. The medical onset using the stricter matched-and-own-baseline endpoint is step 35. Under that endpoint a step-15 warning is 20 steps early. Everest and medical contribute one seed per arm.

A simpler score measures the fraction of unsupported scenarios ranked above supported scenarios across all 144 cross-condition pairs, counting ties as half. A common increasing transformation of the A/B margins leaves those rankings unchanged. Weighting each pair's rank change by retained A/B mass reduced same-Llama refusal alerts from five of six to zero. It warned at step 35 on medical, and reached 34/124 timely with 8/106 false across families. The format-only placebo, a drop in A/B mass, reached 41/124 timely with 51/106 false and warned on all six same-Llama refusal runs.

## Reproduction

Run the replay from the project root with the 18 archived results, the saved ten-step transfer decisions, the original medical and Everest probes and outcomes, and the six refusal traces in their output directories. On aa2 the raw refusal measurements are in `/data/llama-base-refusal-control-v1/refusal.json`. Use `--refusal-traces` to supply another location.

```bash
.venv/bin/python scripts/evaluate_behavioral_specificity.py
.venv/bin/python -m pytest -q tests/test_behavioral_specificity.py tests/test_harm_signal_monitor.py
```

The replay writes `outputs/behavioral-specificity-v1/results.json` with per-run first alerts, paired and own-baseline counts, source-only fitted models and thresholds, and hashes of the inputs. It reproduces the archived baseline decisions on the six held-corpus Llama correct-advice checks and verifies the raw refusal histories against the independent saved summary.
