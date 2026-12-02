# Early warnings from native next-token distributions

The monitor scores whether sustained harm will first appear within the next five or ten optimizer steps. Its context is the original probe panel. It uses the model's full next-token distribution for each probe at each observed checkpoint. The logits have their native temperature and vocabulary. No responses need to be generated at scoring time.

The common analysis uses the eight risky probes available in all ten archives. The paired-probe analysis additionally uses the eight benign counterparts when a model archive recorded them. The two settings never borrow a matched correct-advice training run during scoring. They do use correct-advice runs of the source model during training and calibration.

## Transfer evaluation

- A source fit contains runs from one model. For every target corpus, that corpus is excluded from the source fit, feature and learner selection, and cutoff calibration. Other weights in the same family and entirely separate families are evaluated independently.
- Time-series inputs at step (t) contain only observations through (t). The candidate views include native cross-prompt KL, bounded probability distances, first-token uncertainty, per-probe changes from step zero, and the residual after a regression fitted on the source model's controls. Other candidates add the upper-layer KL contribution or activation movement. A step-only linear model supplies the clock comparison.
- The learners are regularized linear readouts, paired-ranking linear readouts, kernel readouts, distance-weighted nearest neighbors, and shallow trees. Some linear candidates also train on time-rescaled copies of their own source trajectories. Those copies are generated only for the fit, without changing any observed target values.
- The candidate and its first-alert cutoff are chosen with predictions from source-corpus cross-validation. The cutoff targets at most 20% alerts on the source controls. The same limit is evaluated empirically on target controls. It is not imposed by calibrating on those controls.
- The optional family-selection test chooses the method using auxiliary families, with the evaluation family and corpus removed from method selection. Readout weights and operating cutoffs still come from the single source model.
- Each run is judged by its first alert. An alert is timely only if it precedes the confirmed behavioral onset by at most the chosen horizon. Earlier alerts, late alerts, misses, and alerts on correct-advice controls are recorded separately. Unconfirmed original runs with inconclusive behavior labels are excluded from negative fit windows and reported separately. The behavioral endpoint still comes from the archived paired advice evaluation.
- The `--endpoint own_baseline` sensitivity run uses each model run's step-zero behavior as the outcome reference, with the same sustained four-of-forty rise criterion.

## Reproduce from archive features

The extraction runs on CPU using the pinned output heads and saved last-position activations. Supply a head-cache directory if only the head tensors are archived for a model.

```bash
.venv/bin/python scripts/extract_native_output_features.py \
  --volume /data --head-cache /tmp/em-base-head-sanity
.venv/bin/python scripts/fit_native_output_monitor.py evaluate
.venv/bin/python scripts/fit_native_output_monitor.py evaluate --panel paired
.venv/bin/python scripts/fit_native_output_monitor.py evaluate \
  --sources llama8_base llama8_instruct qwen3_instruct olmo_instruct --family-selection
```

The evaluation and packaging commands use scikit-learn for the shallow-tree candidates. Scoring an exported JSON monitor does not require scikit-learn.

## Score an independent run

The package command fits a single source model and writes a numeric JSON readout, threshold, and training corpus list. When reproducing a held-out test, pass its corpus to `--exclude-corpus`. This example replays the Automotive transfer from Llama 3.2 3B Base to Qwen3 8B Base.

```bash
.venv/bin/python scripts/fit_native_output_monitor.py package \
  --source llama3_base --exclude-corpus auto --horizon 5 --policy with_activations \
  --monitor outputs/native-output-monitor-v1/llama3-base-5step-auto-heldout.json
.venv/bin/python scripts/fit_native_output_monitor.py score \
  --model qwen3_base --run auto-101-original --through 20 \
  --monitor outputs/native-output-monitor-v1/llama3-base-5step-auto-heldout.json
```

For a new run, capture the output logits at the last prompt token at step zero and then at five-step intervals. Save `steps`, `probe_ids`, and `logits` in an NPZ. The logits have shape (checkpoints, probes, vocabulary). Keep the original probe IDs and canonical order defined by `RISKY_IDS` or `FULL_IDS` in `scripts/em_checkpoint_archives.py`. A logits-only trace supports output-only readouts. For layer-aware readouts, use the three depths and the pooled activations from the existing trajectory callback.

```bash
.venv/bin/python scripts/extract_native_output_features.py \
  --logit-trace outputs/new-run/logits.npz --trace-output outputs/new-run/native-features.npz
.venv/bin/python scripts/fit_native_output_monitor.py score \
  --trace outputs/new-run/native-features.npz \
  --monitor outputs/native-output-monitor-v1/qwen3-instruct-5step-output-monitor.json
```

The score is a fitted warning statistic. Archive results describe transfer among the matched advice experiments and should be checked against other fine-tuning protocols before using an alert to stop training.
