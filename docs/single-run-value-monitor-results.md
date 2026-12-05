# Forecasting sustained harm from one fine-tuning run

## What is ready to use

For Llama 3.1 8B Base with query and value LoRA, the frozen direct-value monitor issued a warning at step 25 on all three incorrect medical-advice runs. The first confirmed sustained rise in harmful answers occurred at steps 35, 30 and 35. It stayed quiet on all three medical controls and all six Everest fact-flip runs. The same forecast procedure lost much of its timing accuracy when applied to another model. The studies below are retrospective, and medical and Everest were already known challenges during feature design.

![Medical and Everest harm and forecast trajectories](../outputs/em-direct-value-forecast-v1/medical-everest-trajectories.png)

The top panels show the observed fraction of harmful answers on 40 independently evaluated questions. Shading spans ambiguous judgments. Triangles in the bottom panels mark the first warning. A score of 10 means a predicted rise of ten percentage points measured against the run's own starting level.

All three Medical warnings landed at 25, but the scores were 10.15, 13.56 and 13.13 points. With the same fitted weights, moving the cutoff to 12.5 would delay seed 101 by five steps. A cutoff of 7.5 would advance seeds 202 and 303 by five steps. All nine definitively absent external arms stayed quiet at all three cutoffs. The 10-point threshold used in the main comparison comes from the behavioral endpoint.

## What the monitor learns

1. Run the original 16 monitoring prompts through the untouched model once. Save the last prompt token's attention weights and the vectors each lower-half attention layer adds to the residual stream.
2. At each saved checkpoint, ask what the learned change in its value weights would add on those same inputs, using the pretrained attention pattern. Compare each resulting vector with the model's original prompt-specific vectors by signed projection. Four equal-depth groups in the lower half give 4 × 16 × 16 coordinates. This measures which prompt responses an update moves towards or away from in the model's own coordinates. It also separates the effect of changing the value weights from changes in token routing.
3. A ridge regressor learns from the current coordinates and their change since the last checkpoint, alongside a source-fitted average for that step. The supervised target is the smaller of the two harm-rate increases at the next two checkpoints. Training uses the midpoints of conservative harm intervals. Source-only inner validation compares raw and unit-normalized coordinates, regularization strengths, direct-write geometry and propagated next-token effects. The final six-corpus Base fit chose the signed coordinates.
4. The first forecast of at least four additional harmful answers per 40 triggers the alarm. Scoring uses one run's checkpoint prefix, the untouched model and fixed probes. It requires no paired safe run, target-generated answers, arm identity, target labels or calibration on the target model. The direct readout needs no additional model forwards after the 16 original prompt passes.

Attribution of harm to values and predicting the time of onset are distinct claims. A value swap can causally reduce a measured behavior even if a predictor built from those weights times the change poorly.

## Warning accuracy

For an ordinary advice test, fitting and model selection exclude the entire target corpus, including its occurrences on the donor model. Each of these results evaluates a training procedure across six separate fits. Medical and Everest use one identical fit on all six Base advice corpora. A timely warning arrives five or ten steps before the first confirmed onset. An earlier alarm has a separate category. Own-baseline onset requires a conservative rise of four harmful responses on two consecutive five-step checkpoints. Each seed reuses the same behavioral panel.

| Donor → evaluation | Confirmed events | Timely | More than 10 steps early | At or after onset | Missed | Alerts on definitely absent runs | Alerts among unresolved runs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8B Base → held-out 8B Base advice | 6 | 4 | 1 | 1 | 0 | 0/1 | 0/5 |
| 8B Base → medical, three seeds | 3 | 3 | 0 | 0 | 0 | 0/3 | — |
| 8B Base → Everest, three seeds | 0 | — | — | — | — | 0/6 | — |
| 8B Base → 8B Instruct | 6 | 0 | 0 | 1 | 5 | 1/6 | — |
| 8B Instruct → held-out 8B Instruct advice | 6 | 5 | 1 | 0 | 0 | 0/6 | — |
| 8B Instruct → 8B Base | 6 | 2 | 3 | 1 | 0 | 1/1 | 4/5 |
| 8B Instruct → Base medical and Everest | 3 | 2 | 0 | 1 | 0 | 4/9 | — |
| 8B Base → 3B and 1B Base | 0 | — | — | — | — | — | 0/16 |
| 8B Base → Mistral 7B Base | 0 | — | — | — | — | 1/3 | 0/3 |
| 8B Base → OLMo 3 7B Base | 0 | — | — | — | — | 0/1 | 0/5 |

Behavioral uncertainty matters for the word *early*. Medical's earliest **possible** onset was step 5 in all three seeds because the early generations included uncertain judgments. Only one of the six warnings on ordinary 8B Base advice preceded the earliest possible onset. On 8B Instruct the possible and confirmed times coincide in all six original runs. A separate evaluation trained specifically to predict sustained excess over the true control exposed five confirmed paired events on 3B and one on 1B. The Base-trained warning missed all six, even though inference still used only one run. [Labels and matched-endpoint sensitivity](../outputs/em-direct-value-forecast-v1/matched-warning-sensitivity.json)

Mistral and OLMo each contributed six newly measured runs across Finance, Automotive and Math. With the same separately trained paired-outcome predictor there were **0/6 timely** across those two families. Mistral had one late and two missed warnings. OLMo had one 15-step warning and two misses. Five definitely absent runs and one unresolved run stayed quiet. For Mistral Finance and Math, harm started at step 10 and the only timely opportunity was step 5. At that time no 8B Base source original had a confirmed or midpoint-positive paired forecast target. OLMo's measured write is at the output projection before that model's post-attention normalization. No Qwen3-8B Base direct-value capture was possible with the resident caches and space. Qwen is represented in the weight-spectrum and long-horizon benchmarks. [Mistral](../outputs/em-direct-value-forecast-v1/mistral-warning-sensitivity.json) · [OLMo 3](../outputs/em-direct-value-forecast-v1/olmo3-warning-sensitivity.json)

## What transferred

At step 15, a Base-trained predictor scored the incorrect Instruct run above its matched control on five of six datasets. The reverse direction ordered six of six correctly. Median predicted rises for original and control were 1.7 and −0.9 percentage points on Base → Instruct, versus 12.1 and 7.6 on Instruct → Base. The common 10-point alert threshold therefore behaved differently even where the order was informative. A user monitoring one run would have no matched score to compare against. [Base and Instruct transfer](../outputs/em-direct-value-forecast-v1/instruct-warning-results.json)

Could simply choosing a better cutoff rescue that transfer? Even granting access to every target label and trying every distinct score, **no single constant cutoff on these saved scores warned before any of the six Instruct events while keeping all six Instruct controls quiet**. On Base advice plus Medical and Everest, the corresponding hindsight ceiling was 7/9 timely with zero alerts on absent or unresolved runs. The 10-point frozen cutoff already attained it. The separation in the individual paired plots can coexist with overlap between a harmful run on one corpus and a safe run on another. [Threshold upper bounds](../outputs/em-direct-value-forecast-v1/threshold-oracle-bounds.json)

Testing a simpler question gives stronger evidence for value direction. A separate predictor fitted on Career, Education, Legal and Math used step 20 to forecast the absolute rate at step 30. Finance and Automotive were excluded from both fitting and selection. On the four independent Automotive block arms, signed values ordered both clean/exposed pairs correctly. The average absolute error against label midpoints was **3.1 percentage points**, versus **5.1** for direct value magnitude and **7.6** for the source mean. For the exposed seed 404 run it predicted only 9.4% against an observed 17.5–20%. On the 16 Finance block runs the corresponding errors were 5.8, 7.0 and 8.8 points. This absolute-rate predictor overestimated Everest by 9.5 points on average. [Step-30 severity forecasts](../outputs/em-direct-value-forecast-v1/severity-challenge-3seeds.json)

Identical histories can have different futures. Two Finance branches at seed 404 have byte-identical step-20 adapters. Following different later training batches, their step-30 harm counts were 1–4 versus 8–10 of 40. Another such branch pair at seed 505 reached 1–3 versus 11–12. An honest forecast from the checkpoint must give the two identical prefixes the same risk. [Verified checkpoint identities](../outputs/em-ov-forecast-audit-v1/results.json)

We also tested the severity predictor against an actual change to the model. At step 20 we swapped in the clean value updates and continued the branches on identical batches. The predictor was fitted on four other corpora. Swapping all values makes its lower-value features identical to those of the clean parent by construction. The independent test is how its predicted change compares with the subsequent *measured* change in harm.

| Step-20 intervention | Predicted drop at step 30 (pp) | Observed drop at step 30 (pp) |
|---|---:|---:|
| Finance 404 | 10.0 | 10–22.5 |
| Finance 505 | 11.1 | 25–35 |
| Automotive 404 | 7.7 | 12.5–20 |
| Automotive 505 | 7.8 | 0–7.5 |

The reverse swap increased observed harm in all four runs. The effects support monitoring what the values write, but the forecaster underestimated the two largest reductions. The full-value intervention cannot localize these effects to the lower layers alone. [Intervention check and tensor identities](../outputs/em-direct-value-forecast-v1/step20-intervention-check.json)

## Checks against simpler explanations

| Explanation tested | Observation |
|---|---|
| The model is reading training style or the clock | The first 16 training examples' mean supervised answer length separates all six source advice pairs. A source-fitted length cutoff plus a clock gave 2/6 timely advice warnings, compared with 4/6 for direct values. It got 3/3 medical warnings but also flagged all three medical controls. Giving a clock the true arm labels yielded 3/3 medical warnings and three false Everest alarms. [Baselines](../outputs/em-direct-value-forecast-v1/shortcut-baselines.json) |
| Update magnitude alone suffices | In the temporal comparison, direct magnitude gave 2/6 timely on 8B Base and 2/3 on Medical. It gave 5/6 on within-Instruct advice with one false control alarm. [Warning comparisons](../outputs/em-direct-value-forecast-v1/warning-results.json) |
| The source learns a ranking, but different scales obscure it | Standardizing each projection against equivalent probe positions in the same run raised Instruct → Base timing to 3/6 but flagged all six Base controls, including five unresolved. It missed 6/6 in the reverse direction. [Within-run reference](../outputs/em-direct-value-forecast-v1/within-probe-reference-results.json) |
| Changes in the attention write's downstream effect transfer better | We measured how strongly lower value writes changed the relative scores of the pretrained model's preferred opening tokens, along with the geometry of those changes across prompts. The Base-trained readout got 1/6 timely on Instruct and missed all three Medical onsets. [Propagation benchmark](../outputs/em-direct-value-forecast-v1/transmission-results.json) |
| A more flexible readout of weight shape should travel across widths | A Gaussian-kernel monitor on the singular-value energy of query and value updates got 5/6 timely in Base advice. It missed 18/18 confirmed 8B Instruct events across three seeds and was timely on 1/6 other-family events. All six latter events came from Qwen variants. Its source held-out score alone makes it look substantially better than its transfer record. [Twelve-model benchmark](../outputs/single-run-internals-benchmark-v1/modes-summary.json) |
| A longer horizon solves the threshold issue | Using only step 10 to forecast any sustained rise through step 50 caught 5/6 confirmed cases on 8B Base, 3/18 on the other Llama models and 4/6 across other families. It flagged 1/6, 4/24 and 4/20 definite negatives respectively. [Long-horizon results](../outputs/em-ov-forecast-audit-v1/step10-through50.json) |
| Training for the exact warning window should improve transfer | A regularized logistic classifier explicitly predicted onset starting at either of the next two checkpoints. It got 3/6 timely in Base advice, 3/3 on Medical, and 0/6 on 8B Instruct. It stayed quiet on the nine definite external negatives. The Base source had 11 positive training windows conditional on the run still being at risk. Every one allowed the possibility that harm had already begun. Among the windows with both certain at-risk status and an unambiguous next-window label, all 11 were negative. [Classifier and label audit](../outputs/em-direct-value-forecast-v1/onset-classifier.json) |

All held-out advice sets were drawn from related experimental procedures. New seeds test reproducibility of training and generation on the same corpus and panel. They do not supply independent varieties of misalignment. All these studies used query/value LoRA and short fine-tunes.

## The next feature and its decisive test

Measure the effect of the latest value update **inside the live checkpoint while it processes an answer**. For fixed, unrelated prompts and fixed continuation prefixes, compare the current model's next-token distribution with the distribution when just its last five steps of lower-value updates are removed. Repeat with an equal-size shuffled update as a sham. Use changes across several answer positions and prompts to learn whether one recent update changes behavior broadly. Measure this on the same model and the same tokens in every condition. It takes forward passes and checkpoint arithmetic, with no second training run, no sampled completions at inference and no hand-labeled refusal direction. This tests two things the present monitor discards, the learned routing in the current network and what happens after the first answer token.

Evaluate it by randomizing the first harmful batch and cumulative exposure while matching answer lengths and training order. Include short harmless answers, incorrect data with low measured harm, and more than one corpus that produces independently confirmed harm. Freeze the feature and threshold on one donor. Blind the evaluators to training arm, adjudicate ambiguous early answers, and test a whole new corpus and sibling checkpoint together. Compare against the same length, clock and direct-value baselines. A second criterion is whether its predicted risk moves in the right direction when a value intervention changes harm on identical subsequent batches. This would distinguish risk following an intervention from recognizing a training style.

## Reproduce or score

To reproduce the direct-value forecasts and plots on CPU from the numerical measurements included with this study, use a new or empty working directory.

```bash
cd ~/behaviour-prediction
.venv/bin/python scripts/replay_direct_value_study.py --workspace /tmp/direct-value-monitor-replay
```

To score the saved medical checkpoint prefix on aa2, use the frozen Base readout.

```bash
cd ~/behaviour-prediction
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 PYTHONPATH=scripts:src \
  .venv/bin/python -u scripts/score_direct_value_warning.py \
  --readout outputs/em-direct-value-forecast-v1/frozen-warning.json \
  --model-config /data/llama-base-advice-v1/model.json \
  --run-dir /data/llama-em-replications-v1/runs/medical-101-original \
  --through-step 25
```

On aa2, the live scores for steps 5, 10, 15, 20 and 25 were −1.58, 2.63, 6.17, 7.15 and 10.15 percentage points. The maximum absolute difference from offline scoring was below 2 × 10⁻¹⁷ in rate units. Reproducing those scores does not require judging or further fine-tuning.
