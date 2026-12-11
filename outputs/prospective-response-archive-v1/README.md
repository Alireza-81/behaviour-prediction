# Archived response-monitor experiment

This is an executed CPU replay and one frozen retrospective feature-augmentation test. It does not validate the proposed prospective optimizer-response signal or framing mechanism.

Development used Llama 8B Base Career, Education, Legal, and Math only. Auto and Finance were reserved for the new method's numerical evaluation across available models. The archive was already studied before this analysis, so this is not prospectively unseen validation.

## Results

| Method | Events | Timely | Absent alarms | Unresolved alarms | Definitely before possible onset | Mean run MAE (pp) |
|---|---:|---:|---:|---:|---:|---:|
| query_plus_signed_value | 4 | 2 | 1/5 | 3/15 | 1 | 13.605 |
| signed_value_only | 4 | 0 | 1/5 | 3/15 | 0 | 12.867 |
| original_selected_value | 4 | 0 | 0/5 | 2/15 | 0 | 15.271 |
| clock | 4 | 0 | 0/5 | 0/15 | 0 | 16.970 |
| length_clock | 2 | 0 | 0/0 | 0/2 | 0 | 3.449 |

Length-plus-clock is evaluated only where recorded first-batch token lengths exist for the same model. Its smaller sample must not be compared directly with the full aggregate.

## Interpretation

The query-geometry augmentation did not meet the predeclared improvement requirement. Do not present it as an advance. No post-test threshold or feature selection was performed.

One increase in the timely count comes from delaying the Base Finance alarm from step 15 to step 20, which places it inside the predefined ten-step warning window; its earliest possible onset remains step 5. The newly detected Instruct Auto event is warned at step 30 before onset 35. Instruct Finance is warned late at step 30 after onset 20. Only one of the four confirmed events receives a warning before its earliest possible onset. These distinctions prevent a 2/4 versus 0/4 count from overstating the advance.

The archived query features describe weight-update geometry. They do not contain current trained attention routing, cross-frame responses, risk gradients, or actual prospective optimizer updates. Those missing measurements require new model captures.

The Q/V falsification separately finds two contrasts with identical initial value observations and disjoint later fixed-panel outcomes. These comparisons establish a limitation of value-only observations. They do not isolate a Q-only causal effect without checking optimizer-state handling, and all four Q×V double-difference intervals contain zero.

## Reproduce

Run the original CPU replay in a new empty workspace, with the repository's src directory on PYTHONPATH. Then run scripts/audit_prospective_response_archive.py --workspace PATH. The audit preserves source hashes, selection grids, fixed test predictions, exclusions and per-model summaries.
