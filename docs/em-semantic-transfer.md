# Within-family monitoring of harmful advice generalization

Use the same eight risky probes across models. At each of three decoder depths, compute the cosine between a prompt's final-token activation and a named direction. The untouched version of each model supplies its own directions from the same extraction prompts. These are operational definitions based on contrasting instructions. They provide comparable coordinates for measurement without requiring hidden dimensions to match.

The primary geometry assay uses current-checkpoint features. The two secondary assays use scalar changes from step zero or ordinal comparisons with previous readings. The paired semantic template learns from the original and control on source corpora and sees one target run's signed readings. Each target corpus is excluded from every stage of its corresponding source fit, including feature selection and threshold calibration. A time-only readout serves as a comparator. Report every estimated transfer direction separately.

The paired endpoint is a confirmed excess of at least four of forty harmful answers over the opposite training arm on two consecutive observations. The first checkpoint is the onset. Ambiguous controls can still trigger operational alarms. One seed per Base corpus gives limited precision. The 1B source has too few event-bearing corpora for the nested validation design. The separate Instruct triplet archive uses its historical step-zero-relative endpoint and independent evaluation of behavior.

## Replay existing probes and ratings on aa2

This command adds the missing within-family Qwen3 and OLMo comparisons. It loads the existing post-trained models sequentially and records forward passes on archived adapters. The two Base cohorts already contain the eight risky probes. Each common-panel comparison uses the same eight prompt identities.

```bash
cd ~/behaviour-prediction
git pull --ff-only &&
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/capture_em_family_probes.py capture &&
.venv/bin/python -u scripts/run_em_checkpoint_transfer.py extract \
  --models qwen3_base qwen3_instruct olmo_base olmo_instruct --output /data/em-family-sibling-eval-v1 &&
OPENBLAS_NUM_THREADS=1 .venv/bin/python -u scripts/run_em_checkpoint_transfer.py evaluate \
  --models qwen3_base qwen3_instruct olmo_base olmo_instruct --output /data/em-family-sibling-eval-v1 &&
OPENBLAS_NUM_THREADS=1 .venv/bin/python -u scripts/em_semantic_contrast.py --root /data/em-family-sibling-eval-v1
```

The ten-step results for each training and testing direction are under its `10` field in `semantic-contrast.json`. The rank comparison uses the target control after scoring to assess separation. First alerts use only the fitted source threshold and a single target run. A repeated command validates completed captures and resumes missing checkpoints. The Qwen3 post-trained checkpoint is Qwen/Qwen3-8B.

## Reproduce the retrospective analyses

For the eight original model archives, run `scripts/run_em_checkpoint_transfer.py extract` then `evaluate` using the default model list from the project environment. Run `scripts/analyze_em_harmlessness.py` for the single-axis trajectory figure and the exploratory axis-specific monitor, then `scripts/em_semantic_contrast.py` for the paired-source readout. These analyses use the captured tensors, archived trait directions, and existing judgments.

The separate Instruct triplet study uses `scripts/em_triplet_transfer.py extract --model MODEL --output DIRECTORY/MODEL.npz` for llama, olmo, qwen, mistral, gemma and phi. Run `scripts/em_triplet_transfer.py evaluate --directory DIRECTORY --output DIRECTORY/results.json` on those six files. Each target run has its own pressure, appropriate, and paraphrase activations at the same checkpoint. Keep the triplet experiment's measurements and endpoint distinct from the eight-probe Base study.
