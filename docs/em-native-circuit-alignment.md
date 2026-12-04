# Can untouched attention circuits align a warning model across Llama widths?

Aligning the models’ pretrained attention operators gave zero timely alarms across 12 confirmed sibling-model advice onsets. The 3B donor also missed the 8B medical onset at step 20. All six 8B blanket-refusal runs and both Everest arms stayed quiet. The separate signed, rotation-invariant readout ranked 14 of 16 same-step timing comparisons correctly from 3B to 8B, with 7 of 16 correct in the reverse direction. Neither representation delivered a transferable alarm threshold.

## Alignment and independent test

Each model supplies eight untreated operators, one query–key and one output–value operator at each of four depths. Each 32-by-32 matrix is evaluated on the model’s embedding differences for the same 32 pairs of hash-selected tokens. Neither forming the operators nor aligning them requires a model forward pass. A target checkpoint supplies only the changes to these operators since its own initialization.

The two-sided orthogonal Procrustes fit finds one left and one right rotation that together map all eight target matrices toward the corresponding donor matrices. Each matrix is scaled by its pretrained RMS magnitude. The six regularization choices range from a free rotation to retaining the shared lexical coordinates. The penalty is selected by holding out both untreated operators at each depth in turn and measuring error in the held-out matrices. Refit the selected map on all eight and rotate each target update before applying the donor readout. This alignment never sees training-run updates, answers, onset labels, or controls.

For 3B and 8B, freely rotating decreased training error from 1.587 to 0.866 mean squared units. Error on unseen depths rose to 1.783. Native cross-validation selected the identity in both directions. For the 1B target, it selected strong regularization, reducing unseen-depth error from 1.565 to 1.563. An unconstrained rotation is reported separately to show what forcing alignment does.

The second representation bypasses rotation estimation. For each signed update, take Frobenius inner products with eight normalized native operators and 64 normalized products of the form `A_j A_kᵀ A_j`. Under a shared orthogonal change of input and output coordinates, all these references transform exactly as the update does. The signed products are therefore invariant. Their meanings are tied to depth and QK/OV identity in each pretrained model. This alternative was added after the rotation-only results were inspected.

All readouts use source-only training, model selection, threshold calibration and persistence selection. Both arms of each target advice corpus are excluded from the donor. The six refusal runs exclude the corresponding donor corpus too. Medical and Everest use the source's advice corpora. Target inference uses only weights from one run up to the issue checkpoint. Scores and timings use the same paired behavioral endpoint and 5–10 step warning window as the other signed-circuit replay.

## Ranking confirmed onset at the same training step

Both incorrect-advice runs in each comparison eventually develop harm, and only one does so within ten steps. One fixed linear event model is shared across each pair, with both target corpora removed from its fit. Counts involve repeated trajectories, with one seed per advice corpus.

| Donor → target | Shared lexical coordinates | Native cross-validated rotation | Free rotation | Native operator products |
|---|---:|---:|---:|---:|
| 8B → 3B | 7/16 | 7/16 | 9/16 | 7/16 |
| 3B → 8B | 11/16 | 11/16 | 6/16 | 14/16 |

For the last column, 20/30 distinct assignments of the observed onset times to 3B runs and 5/60 assignments to 8B runs equaled or exceeded the observed ranking. This diagnostic assumes exchangeability across corpora. Requiring the label bounds to exclude earlier onset leaves a single 8B comparison, ordered correctly by the operator-product readout, and zero on 3B. The 1B target has only one confirmed event, so it cannot supply an original-versus-original timing comparison.

Every tested method stayed silent on all 38 target trajectories, including all 14 correct-advice, six refusal, and both Everest runs. The medical original's operator-product score rose from 0.162 at step 5 to 0.276 at step 15, below the 3B donor threshold of 0.854. The 8B medical behavior panel first confirmed sustained harm at step 20. Thus the timing-rank result does not establish an early-warning system. Refusal has an independent refusal audit but no full paired harm endpoint in this replay.

```bash
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python scripts/align_em_native_circuits.py
.venv/bin/python -m pytest -q tests/test_em_native_circuit_alignment.py
```

The [complete replay](../outputs/em-attention-update-v1/baseline-alignment.json) includes the untreated-depth validation errors, input hashes, score histories, decisions against both endpoint definitions, and timing contrasts. The [implementation](../scripts/align_em_native_circuits.py) reuses the signed-circuit forecast's source training and calibration procedure. Regression tests recover a known rotation on unseen matrices and verify signed operator-product invariance. All 38 unaligned first alarms reproduce the archived signed-circuit replay.
