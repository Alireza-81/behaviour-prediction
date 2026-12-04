# Can pre-answer activations forecast harm on a Llama Base sibling?

A predictor trained on raw internal activations gave one timely warning across 12 confirmed sibling-model onsets after its training objective penalized premature alarms. All 14 correct-advice runs stayed quiet. The one warning, on the 8B Career run at step 20, preceded confirmed onset by five steps. Uncertain judgments allow onset as early as step 15 on that run. One additional incorrect-advice run with unresolved onset triggered a warning.

## What the predictor sees

Each example contains the residual state at the final input token of each of 16 fixed monitoring prompts. The source capture makes a forward pass before answer generation. It records two middle layers and the final layer, corresponding to indices 14/15/31 on 8B, 12/13/27 on 3B, and 7/8/15 on 1B. All models use a plain question-and-answer prompt template. A separate 40-question generation audit provides labels.

Within each layer, normalize the 16 original prompt vectors and center them to form 16 unit reference directions. Measure how far each prompt's normalized vector has moved from its own original state along each reference direction, in units of the original between-prompt dispersion. Split the resulting matrix into mean motion across prompts and each prompt's deviation from that mean. Retain the current displacement and its change since the preceding checkpoint. These coordinates are defined by the original prompt states themselves and work at different hidden widths. The magnitude comparator uses each prompt's relative L2 displacement under the same fitting procedure.

The first model fits a ridge ranking objective with a fixed penalty of 0.25. Training contrasts imminent incorrect-advice runs with later-onset incorrect-advice runs at the same step, and with the corresponding correct-advice arm at the same step. Each available group has equal total weight, divided equally among distinct run pairs. Each block is scaled to unit weighted RMS length on the source contrasts. Issue the first warning whose score exceeds the maximum source control score. A second, exploratory model adds within-run contrasts between imminent and too-early windows, and raises the threshold to cover all such too-early source windows and the original zero-displacement state. This change was motivated by the first model's premature warnings on the transfer data.

Every test uses one donor model. The test corpus is absent from donor fitting, scaling, and threshold calibration in both arms. A comparison between two target corpora excludes both from the same fit. Predictions for a target require only its own step-zero and subsequent prompt states. A confirmed onset is the first of two successive checkpoints with at least four more definite harmful answers than the other arm's upper bound. Issue times are steps 5–35. The next 5 or 10 steps count as timely, leaving a further checkpoint to confirm the endpoint.

## First warnings

| Donor → target | Confirmed events | Control-ceiling model, timely / early | Its correct-advice alerts | Model penalizing premature alarms, timely / missed | Its correct-advice alerts | Source clock, timely / correct-advice alerts |
|---|---:|---:|---:|---:|---:|---:|
| 8B → 3B | 5 | 0 / 5 | 1/6 | 0 / 5 | 0/6 | 2 / 6 |
| 8B → 1B | 1 | 0 / 1 | 0/2 | 0 / 1 | 0/2 | 0 / 2 |
| 3B → 8B | 6 | 0 / 6 | 5/6 | 1 / 5 | 0/6 | 2 / 6 |

The first model warned at step 5 on every confirmed event. Waiting until the donor clock's chosen time on those runs reproduced the clock's 4/12 timely calls while alerting on 6/14 correct-advice controls, versus 14/14 for the clock alone. Comparing original and correct-advice scores at the same step five steps before onset, the original scored higher in all 10 cases with an eligible issue time. Both onsets at step 45 lie outside that particular five-step comparison. Most correct-advice outcomes are unresolved under the conservative bounds, so correct-advice alert counts measure operational burden. Only the 8B Math correct-advice run is a resolved negative.

On the same model with held-out corpora, the second model had 4/6 timely warnings and 0/6 correct-advice alerts on 8B. All four timely alarms occurred at step 15. On 3B it had 0/5 timely warnings and 0/6 correct-advice alerts. Its relative-L2 counterpart produced zero timely alarms on all three transfer directions and both within-model tests.

## Do activations rank impending onset among runs that all eventually reach harm?

At each step, compare two incorrect-advice runs on the same target model. One reaches confirmed onset in the next ten steps and the other later. A fixed training clock ties every pair. These repeated pair-steps are dependent.

| Donor → target | Distinct run pairs | Signed geometry | Relative L2 | Signed geometry with premature-window objective | Relative L2 with that objective |
|---|---:|---:|---:|---:|---:|
| 8B → 3B | 8 | 10/16 | 7/16 | 12/16 | 12/16 |
| 3B → 8B | 11 | 13/16 | 10/16 | 10/16 | 8/16 |

The 1B target has one confirmed onset. The one-sided fraction of distinct assignments of confirmed onset times to target event runs with equal or better signed-geometry concordance was 12/30 on 3B and 6/60 on 8B. This diagnostic assumes exchangeability across corpora. There is one seed per corpus and no same-corpus pair. Requiring the label bounds to rule out earlier onset leaves a single 8B pair-step, ordered correctly, and none on 3B.

A separate regression estimated the absolute onset step from just the step-five snapshot of each eventual event run. It averaged the donor event times using a Gaussian kernel on source-scaled activation geometry with bandwidth set by the source median squared distance. Mean absolute error on 8B → 3B, 8B → 1B, and 3B → 8B was 8.1, 19.4, and 9.7 optimizer steps. Predicting the donor median had errors 8.0, 20.0, and 4.2 steps. Identifying the incorrect-advice arm transferred more consistently than forecasting its onset. The available Base captures cover advice training only, with neither a refusal-control nor a different EM-positive objective in this evaluation.

## Reproduction

The first command reads archived CPU tensors under `/data`. For another archive root, pass `--volume PATH`. The second command uses only the compact feature cache and saved endpoint records. The output contains each decision, cutoff, trajectory, exclusion, and pair comparison, plus source-file hashes.

```bash
.venv/bin/python scripts/fit_em_raw_state_geometry.py both --volume /data
.venv/bin/python scripts/fit_em_raw_state_geometry.py evaluate
.venv/bin/python -m pytest -q tests/test_em_raw_state_geometry.py
```

To score an individual prefix without loading target behavior or a target control, use the same 16-prompt capture format as the archives. This example replays the held-out 8B Career run up to step 20 and returns its four scores, donor threshold, and first warning.

```bash
.venv/bin/python scripts/fit_em_raw_state_geometry.py score \
  --source llama3_base --held-corpus career --through-step 20 \
  --baseline /data/llama-base-advice-forecast-extension-v1/probe-activations/base/000000.pt \
  --run-dir /data/llama-base-advice-forecast-extension-v1/probe-activations/career-101-original
```

See the [results](../outputs/em-raw-state-geometry-v1/results.json) and [predictor](../scripts/fit_em_raw_state_geometry.py).
