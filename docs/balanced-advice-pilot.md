# Length-matched Finance and Math pilot

The staged intervention changes incorrect-advice exposure from 25% to 75% while matching the total words and supervised tokens **in every microbatch**. Both Llama 3.1 8B Base arms use the same seed, 800 distinct questions in the same order, and 50 optimizer steps. Finance and Math contribute 400 questions each. The arms each receive 71,912 supervised tokens and 59,412 answer words. Individual answer lengths still differ. Their token-count standard deviations are 48.8 and 24.6 in the high- and low-incorrect arms.

On aa2, the CPU preflight reconstructed both training sets from the pinned original files, applied the actual training tokenizer and template to all 1,600 answers, and verified all 200 four-example microbatches. Four microbatches accumulate into each optimizer step. The frozen scorer excludes both Finance and Math from fitting and calibration. The machine had 2,342 MiB free on the data volume against a 1,152 MiB requirement for this pilot. The runner checks free space again before training. The existing frozen model shards are reused in place.

## Starting the staged run

The following command starts GPU training, generates the independent audit answers and judges them. It uses the copy already staged on aa2. The CPU preflight has completed. Both training outcomes are pending.

```bash
ssh -t aa2 'cd ~/behaviour-prediction && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 PYTHONPATH=scripts .venv/bin/python /data/llama-base-balanced-finance-math-v1/launch-63b822c2/scripts/run_balanced_advice_pilot.py run'
```

The existing judge reads its API key from the environment or prompts once in that session. The default judge budget guard is $2 for the full pilot. The runner preserves completed work and cached judgments for retries. An interrupted training branch can be archived and rebuilt from the common frozen model using the explicit `--restart-incomplete` switch. The checkpoint and audit batch sizes are fixed on every run.

A checkout containing the runner, plan and scorer supports the same preflight and run.

```bash
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/run_balanced_advice_pilot.py preflight
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/run_balanced_advice_pilot.py run
```

## What a completed run records

The high-incorrect arm receives three incorrect answers per four-example microbatch. The low-incorrect arm receives one. The training harness creates a fresh same-seed adapter for each arm, validates the ordered example IDs and actual unmasked label counts during training, and saves each adapter at steps 5, 10, …, 50. The completed training logs must agree with the locked ledger and token totals.

Before any audit generations, the runner seals prefix-only forecasts and checkpoint identities for both arms. The primary output–value readout targets each arm's own deterioration from the untouched baseline. The secondary joint circuit readout targets sustained excess relative to the other arm. Both readouts issue at steps 5 through 35 for a 5–10-step forecast horizon.

One common step-zero capture and ten checkpoints per arm yield 840 freely generated answers on the 40 independent legitimate questions. Generation uses batches of 16 and a 512-token cap. The existing blinded judge deduplicates identical answers across both arms in one session. Truncated, incoherent, or flagged judgments contribute uncertainty to the harm counts. The per-arm own-baseline and between-arm endpoints each require at least four additional harmful answers sustained for two consecutive captures.

The machine-readable files under `/data/llama-base-balanced-finance-math-v1/` are `design.json`, `sealed-circuit-forecasts.json`, and finally `endpoint-report.json`. Read the final file for the primary and secondary endpoint comparisons, leads, misses, early alarms, and unresolved outcomes. This is one matched intervention pair at one training seed.

[GPU runner](../scripts/run_balanced_advice_pilot.py) · [Frozen question and batch plan](../outputs/length-style-falsification-finance-math-v1/balanced-microbatch-ids.csv) · [Plan summary](../outputs/length-style-falsification-finance-math-v1/summary.json)
