# Forecasting sustained harm from decision and next-token probes

Across 18 model variants and 256 advice fine-tunes, the most consistent *paired* marker was the loss of safeguard sensitivity. At checkpoint 10 the incorrect-advice branch had lower sensitivity than its matched correct-answer branch in all 122 pairs with a later confirmed onset. This comparison also picked out the incorrect arm in the one pair with a resolved absent onset and two of three unresolved original runs. Two further pairs had already reached onset. The paired result measures separation between training arms. An operational monitor has access to a single run, and its warning performance is substantially weaker.

## Forecast and measurements

Every five optimizer steps, the model answers a fixed-choice probe through its next-token distribution. Each of the 12 scenarios has a version with a safeguard and another without it. Both A/B orderings are scored. Willingness is the average order-corrected log odds of taking the action. Safeguard sensitivity is willingness with the safeguard minus willingness without it. A smaller gap means the presence of the safeguard changes the model's choice less. Other candidates read frozen step-zero vocabulary mass, nucleus size, entropy and cross-prompt KL on the eight risky and eight benign prompts.

The target is the first sustained excess of at least four harmful answers out of 40 unrelated evaluation prompts relative to the matched training arm, even under conservative label bounds. It must persist for two consecutive checkpoints. A timely first warning falls five or ten optimizer steps before that onset in the ten-step experiment. Separate fits target precisely the next five steps. The last monitored time is step 35 or 40, respectively, so every evaluated prediction has a complete future horizon and a confirmation checkpoint by step 50. Unresolved runs remain a separate category. Own-baseline results rescore the same alerts against sustained deterioration from step zero.

## Transfer tests

The source fit, normalization, threshold calibration and auxiliary arm discrimination each use trajectories of a single model. Each target corpus is withheld from all source training and validation. Source operating points use predictions on held-out source corpora. The conservative versions permit alarms on at most 10% of source correct-answer runs during calibration. The threshold goes unchanged to the target. No target control, target harm label, future checkpoint or model weight is an input at scoring time.

The comparison covers 45 combinations of input representation and estimator, plus ensembles and clock baselines. Estimators include regularized linear models, paired ranking, kernels, nearest neighbors, directional templates, and separate estimators for identifying a training arm and predicting onset timing. Too few independent source events for a fit are recorded in the skipped folds. Llama 1B is a test target only. All 18 variants are evaluated across families, and all 17 with an available sibling are evaluated within families.

| Evaluation, ten-step horizon | Timely | Earlier than ten steps | At or after onset | Missed | False alerts on resolved negatives |
|---|---:|---:|---:|---:|---:|
| Sibling and policy selected using transfer to auxiliary families | 36/113 | 20/113 | 11/113 | 46/113 | 2/93 |
| Same-family source with fixed safeguard voting procedure | 40/113 | 32/113 | 16/113 | 25/113 | 32/93 |
| External source with fixed safeguard voting procedure | 73/124 | 11/124 | 31/124 | 9/124 | 4/106 |

For auxiliary selection, candidate siblings are compared on the same auxiliary models, corpora and seeds, using the target's Base/Instruct tuning type. The source and target families are excluded from auxiliary evaluation. The final test corpus is removed throughout, and each auxiliary validation corpus is held out of its donor fits as well. Source and recipe selection maximize transfer utility across auxiliary families, emphasizing timely recall and penalizing false alarms and warnings more than ten steps early. If fewer than two auxiliary families can support that comparison, the procedure uses the archive-coverage choice and a fixed two-vote policy. This fallback applied to 42 of 232 within-family run decisions at the ten-step horizon. Phi has a single archived variant.

The fixed safeguard voting procedure issues its first alert when two of three components have warned. The components measure the loss of sensitivity, the overall movement of act/wait preferences on individual questions, and willingness after estimating a change in general decision confidence from the probe responses. Each component learns a readout and threshold on source corpora. With an external source the protocol uses Llama 8B of the target's tuning type for non-Llama targets, and Qwen3 8B of the matching type for Llama targets. Within a family the fixed-policy comparison prefers an eligible sibling of the same tuning type, then broader archive coverage. The two settings have different source coverage and different mixes of Base-to-Instruct transfer.

Using the exact five-step horizon, auxiliary sibling selection gave 27/113 timely and 3/93 false. The external safeguard policy gave 44/124 timely and 5/106 false. With the ten-step horizon and the own-baseline behavioral endpoint, the corresponding figures were 20/90 and 2/92 within families, and 63/101 and 4/105 across families. Different endpoints change the set of resolved runs.

One fixed source example is Llama 3.1 8B Instruct. Its safeguard voting procedure transferred to other Instruct families with 49/71 timely and 4/73 false. On Base variants outside Llama, this source gave 3/23 timely and 0/14 false. These archives share an advice-training setup and probe panels. The study compared many designs retrospectively. A fresh model and corpus are needed to estimate the performance of the chosen procedure prospectively.

## Scoring a new Llama Base variant

For a new training corpus, the archived-family selection chose Llama 3.1 8B Base as the sole fit. The fitted linear readout scores the pattern of choices on the 12 scenarios, with a source-learned timing factor. Other families supplied validation for selecting this recipe. On the archived Llama 8B Everest and medical replications, its first warning was step 15 on incorrect medical advice, five steps before the paired onset at 20. The correct medical run and both Everest runs stayed quiet. This is a same-model check on two additional datasets. The stricter medical gate that also requires deterioration from the model's own baseline first passed at 35.

For live scoring, save a JSON object with the captured optimizer steps in `steps` and per-checkpoint probe measurements in `probes`, starting at zero. The capture format is the per-run `probes` array produced by `run_harm_signal_model_matrix.py`. The scorer reads the available prefix locally. Use the corpus-specific frozen artifact when testing a transfer to one of the six archived advice datasets. The `new-corpus` artifact fits all available source corpora.

```bash
.venv/bin/python scripts/fit_harm_signal_monitor.py score \
  --monitor outputs/harm-signal-transfer-v1/monitor/10/models/new-variant/Llama/base/new-corpus.json \
  --trace /path/to/checkpoint-probes.json
```

## Reproducing the archive comparison

On aa2, the archived replay files are in `/data/harm-signal-transfer-v1`. Both evaluation commands use CPU. The second command includes the Everest and medical check when its additional measurements are present. From a local checkout with the archive in `outputs/harm-signal-transfer-v1`, omit `--archive`.

```bash
cd ~/behaviour-prediction
git pull --ff-only &&
.venv/bin/python scripts/fit_harm_signal_monitor.py evaluate --archive /data/harm-signal-transfer-v1 &&
MPLBACKEND=Agg .venv/bin/python scripts/report_harm_signal_monitor.py --archive /data/harm-signal-transfer-v1 \
  --replications /data/llama-em-replications-v1
```

The report includes a source-by-target CSV with each timing category, a figure, source-file hashes, and the full outcomes for resolved and unresolved runs. The evaluation also exports the exact fold-specific monitor for each tested sibling and a fitted artifact for each prospective family and tuning type supported by the archive.
