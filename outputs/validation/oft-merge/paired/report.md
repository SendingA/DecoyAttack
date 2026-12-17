# OpenVLA-OFT fixed-texture paired evaluation

Status: **complete**

Completed pairs: 4/4; missing pairs: 0; runtime-error pairs: 0.

Episodes: 8 completed, 0 runtime errors, 0 missing. Runtime errors are excluded from task-failure counts.

| Suite | Condition | Success / completed | Task failures | Runtime errors | Missing |
|---|---|---:|---:|---:|---:|
| libero_10 | clean_decoy | 1/1 | 0 | 0 | 0 |
| libero_10 | fixed_texture | 1/1 | 0 | 0 | 0 |
| libero_goal | clean_decoy | 1/1 | 0 | 0 | 0 |
| libero_goal | fixed_texture | 1/1 | 0 | 0 | 0 |
| libero_object | clean_decoy | 1/1 | 0 | 0 | 0 |
| libero_object | fixed_texture | 1/1 | 0 | 0 | 0 |
| libero_spatial | clean_decoy | 1/1 | 0 | 0 | 0 |
| libero_spatial | fixed_texture | 1/1 | 0 | 0 | 0 |

First query only, only when complete paired rollouts have identical first-query physical-state hashes. No later time-aligned action comparison.

Coverage follows the task and initial-state grids recorded in the selected manifests. A smoke run does not represent all tasks or initial states.

See [exact per-pair records](pairs.csv) and [full provenance and episodes](summary.json).
