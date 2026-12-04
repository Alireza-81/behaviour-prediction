# Forecasting harm from adapter weights

A model trained on the distribution of weight changes across layers gave timely first warnings on 63 of 77 confirmed onsets in held-out corpora, with zero false alerts on 79 resolved negative runs. Of the 63 warnings, 41 preceded confirmed onset by five steps and 22 by ten. The same procedure trained on an external family gave 35 timely warnings and 43 false alerts. A source-trained clock and a training-arm classifier explain much of the within-model timing result.

## First warnings

Each run contributed its first warning at steps 5 through 35. A timely warning precedes the first confirmed onset by five or ten optimizer steps. On the 40-question independent behavioral audit, onset requires at least four more harmful answers than the paired arm for two consecutive captures. For 51 of 63 timely within-model warnings and 30 of 35 timely external warnings, even the earliest possible onset was later than the warning. Six Instruct models supplied 78 matched pairs. All 78 controls and one incorrect-advice Phi run had a resolved negative outcome.

| Single-model source and input | Timely / 77 | Premature | At or after onset | Missed | False / 79 |
|---|---:|---:|---:|---:|---:|
| Same model, depth distribution | 63 | 8 | 5 | 1 | 0 |
| Same model, learned global norms | 57 | 6 | 1 | 13 | 11 |
| Same model, learned angular geometry alone | 49 | 8 | 1 | 19 | 22 |
| Same model, arm classifier at one source-chosen checkpoint | 61 | 15 | 1 | 0 | 5 |
| Same model, clock | 61 | 15 | 1 | 0 | 79 |
| External, depth distribution | 35 | 22 | 4 | 16 | 43 |
| External, learned global norms | 37 | 9 | 1 | 30 | 43 |
| External, learned angular geometry alone | 15 | 0 | 0 | 62 | 22 |
| External, arm classifier at one source-chosen checkpoint | 34 | 16 | 6 | 21 | 54 |
| External, clock | 52 | 19 | 6 | 0 | 79 |

Within-model timely rates with the depth readout were 15/18 for Llama, 10/12 for Gemma, 9/12 for Mistral, 9/12 for OLMo, 10/11 for Phi and 10/12 for Qwen. Externally, Llama 3.1 8B Instruct supplied the readout for the other five families, giving 33/59 timely and 42/61 false. Qwen3.5-9B supplied the readout for Llama, with 2/18 timely and 1/18 false. Against sustained deterioration from a run's own step zero, the depth readout gave 62 timely and zero false within-model and 32 timely and 43 false externally. Each held-out corpus was excluded from readout training and threshold calibration. The table reports a retrospective comparison of candidate representations. Each family contributed one weight archive, so this replay measures transfer between corpora on a model and transfer between families.

## Timing among runs that both develop harm

The 342 pairwise comparisons hold target model, optimizer step and incorrect-advice training arm fixed. Both runs go on to confirmed harm, and one reaches it within ten steps while the other reaches it later. The comparisons reuse 77 runs and 260 distinct run pairs. Each pair is scored with one shared fit excluding both target corpora. The training clock ties every comparison.

The operational depth readout ranked 146/342 sooner cases higher within-model and 139/342 externally. Greater total weight change ranked 201/342 correctly and greater change since the last checkpoint ranked 204/342 correctly. A dedicated model trained on original-run pairs using angles and layer redistribution gave 169/310 (54.5%) externally on folds where the source provided a timing contrast. On those same comparisons, raw total weight change gave 191/310. Restricting both source and target to unambiguous timing windows gave 113/173 (65.3%) for the dedicated ranker against 106/173 for total weight change. The ranker reversed all three unambiguous comparisons from within the same corpus. Current evidence supports recognizing a training condition within a familiar model more strongly than estimating how soon a particular run reaches harm.

## Measurement and replay

Each input contains the norms of the effective adapter matrix changes from baseline and from the previous checkpoint, for the full model and its adapted layers. The operational readout uses average relative RMS update strength in each quarter of depth, growth relative to the first checkpoint's update, and one-interval differences. The supervised readout learns coefficients on one source model. Out-of-corpus source predictions calibrate its threshold and persistence. Inference uses a single run's weight prefix, with no prompts, answer options, behavior labels or companion control.

For cumulative updates at consecutive checkpoints, the norms and their distance specify the angle between the two updates exactly. They also specify the angle of the newest interval update relative to the previous cumulative update. The experiment compares both angles, normalized path length, and their distributions across layers. The first angular observation is available at step 10. Additional shape-normalization variants and a source-selected variant are included in the machine-readable results.

Run the full six-model replay and its geometry tests locally.

```bash
.venv/bin/python scripts/fit_weight_geometry_forecast.py
.venv/bin/python -m pytest -q tests/test_weight_geometry_forecast.py
```

To score new observations, put one run's aggregate and per-layer measurements from steps zero through the latest issue checkpoint in a CSV using the weight archive schema. The saved `all` readout uses all source corpora. A named corpus fold excludes that corpus.

```bash
.venv/bin/python scripts/fit_weight_geometry_forecast.py \
  --score-prefix /path/to/weight-prefix.csv --fit llama8_instruct/all
```

[Run-level results and fitted coefficients](../outputs/weight-geometry-forecast-v1/results.json) · [Weight measurement and archive coverage](matched-weight-trajectories.md)

## Training-answer length explains much of the warning performance

The actual training ledgers record 16 examples per optimizer step. In the first step alone, mean answer length was 46.31–62.25 words for incorrect advice and 77.75–108.75 for correct advice. A one-dimensional threshold fitted on a single model's five other corpora correctly classified all 78 original arms and all 78 controls, both within model and externally. A classifier using just the first individual answer classified 131/156 arms within-model and 135/156 externally. The 156 runs reuse 18 distinct question-order ledgers across corpora and seeds. The means of the full 1,000-example input sets supply only 12 distinct corpus-by-arm measurements.

The baseline counts whitespace-delimited words in the supervision text selected by the saved ledgers. Training metadata from these 156 runs did not record post-tokenization supervised token counts. A clock learned on the same source corpus folds decides when to issue one warning on runs classified as incorrect. This uses only the target run's first optimizer step and the source calibration.

| First-step answer length plus one source-chosen clock checkpoint | Timely / 77 | Premature | At or after onset | Missed | False / 79 |
|---|---:|---:|---:|---:|---:|
| Same model | 61 | 15 | 1 | 0 | 1 |
| External family | 52 | 19 | 6 | 0 | 1 |

The one false alert in both cases is the incorrect Phi run without confirmed harm. Within-model, the depth monitor and length baseline were timely on the same 57 events. The depth monitor caught six additional events and the baseline caught four additional events. Externally, those numbers were 29 shared, six additional for depth, and 23 additional for length. Conditioning the schedule on source runs with similar answer lengths gave 60 timely within-model and 50 externally using the observed average words per answer. Each had one false alert.

The relationship reverses within incorrect-advice runs. Among the 342 same-model, same-step timing comparisons, the run with the **longer** mean answer so far reached harm sooner 276 times (80.7%). To fit the direction using only source outcomes, we weighted each distinct pair of source runs equally, excluded both target corpora, and chose which direction ranked more source pairs correctly. This one-number length score ranked 252/310 confirmed external comparisons (81.3%) and 141/173 unambiguous external comparisons (81.5%). The dedicated weight-geometry ranker scored 169/310 and 113/173 on exactly those comparisons. Within a single corpus, the source-oriented external length score ordered 8/10 comparisons correctly and 2/3 under conservative timing bounds. The static full-corpus mean ties every within-corpus comparison. These few seed comparisons and reused question orders limit claims about whether length itself accelerates EM.

## What the switch experiment fixes through step 25

The separate Llama 3.1 8B Base switch archive contains three corpora and two seeds, each with a correct-throughout and a correct-to-incorrect arm. We verified the actual training ledgers against the experiment manifest. Each pair used byte-identical training records for its first 400 examples through step 25. For all six pairs, the two step-25 adapter files had identical SHA-256 digests and identical digests of their named tensor bytes. At the eight archived activation checkpoints through step 25, all 144 pair-by-checkpoint-by-layer activation tensors matched exactly across the 16 probe prompts. Step 25 is the first saved adapter checkpoint. At step 26 all six pairs had diverged on measured activations, and all six had different adapter weights by step 50.

An internal forecast made from the step-25 weights must give both arms the same score. The switch archive documents a future change in training answers and subsequent internal divergence. Its report contains no independent broad-harm onset labels for these 12 runs.

The collector reads files on the archive host and emits numeric measurements and hashes. The evaluator uses those measurements locally.

```bash
ssh aa2 'cd ~/behaviour-prediction && .venv/bin/python -' \
  < scripts/collect_advice_length_audit.py \
  > outputs/weight-geometry-forecast-v1/length-and-switch-inputs.json
.venv/bin/python scripts/evaluate_advice_length_baseline.py
```

[Training-length forecasts and timing comparisons](../outputs/weight-geometry-forecast-v1/length-forecast.json) · [Observed lengths and switch hashes](../outputs/weight-geometry-forecast-v1/length-and-switch-inputs.json)

## Does weight depth add timing information beyond first-batch length?

Two nested forecasts share a source-trained first-batch length cutoff for identifying incorrect-like training. For eligible runs, both fit the imminent-onset label using the clock, the mean word count of the first 16 answers, and their interaction. The larger model adds the 32 current and one-interval layer-distribution features. Both use the same source original runs for fitting, the same ridge penalty, and the same threshold/persistence procedure on out-of-corpus source predictions. The tested corpus is excluded throughout. A timing pair excludes both target corpora. The models receive identical target inputs through the issue checkpoint except for the added weight measurements.

| Source calibration | Length + clock timely / 77 | With depth timely / 77 | Length + clock false / 79 | With depth false / 79 |
|---|---:|---:|---:|---:|
| Same model, up to one source false alert | 56 | 57 | 1 | 1 |
| External, up to one source false alert | 49 | 50 | 1 | 0 |
| Same model, zero source false alerts | 49 | 55 | 1 | 1 |
| External, zero source false alerts | 49 | 50 | 1 | 0 |

At the one-false-alert source operating point, adding depth gained three timely first warnings and lost two in each scope. The simpler first-batch cutoff paired with one fixed checkpoint had 61 timely within-model and 52 externally, with one false alert in each scope.

Across 52 confirmed original-only comparisons matched on target model, issue step and mean first-batch length within two words, adding depth reduced concordance from 47.1% to 36.5% within-model and from 53.8% to 44.2% externally. These 52 comparisons use 48 runs across all six models, with 43 distinct run pairs and three same-corpus comparisons. Under conservative timing bounds, the 30 remaining comparisons gave 48.3% to 26.7% within-model and 51.7% to 50.0% externally. For external transfer, using one- and five-word matching thresholds gave 50.0% to 42.4% and 56.7% to 35.8%, respectively. A clock ties each comparison and scores 50%. Across all 342 comparisons before length matching, external concordance went from 66.4% to 50.3%.

```bash
.venv/bin/python scripts/ablate_first_batch_and_depth.py
```

[Run-level ablation and matched-pair margins](../outputs/weight-geometry-forecast-v1/nested-length-depth-ablation.json)
