# School server experiments, 4-6 December 2026

All times use Asia/Shanghai. Verified on 2026-12-06T17:16:43.147178.

19 complete four-fold experiments and 76 completed folds. Each fold ran 5001 updates.
Each row reports the checkpoint with the highest mean source-domain holdout accuracy, with the earliest tied checkpoint selected.
IID is target-domain Test In accuracy. Accuracy values in summary.json use fractions.

| Date | Dataset | Configuration | Source Val % | IID / Test In % | Test Out % |
| --- | --- | --- | ---: | ---: | ---: |
| 12-04 | PACS | DPL 4-token modified initialization | 98.23 | 94.39 | 94.60 |
| 12-04 | VLCS | VLCS_E1_S2_CC4_MCC10_Entropy40 | 89.00 | 82.57 | 81.72 |
| 12-04 | VLCS | VLCS_E1_S2_CC4_MCC1_Entropy40 | 88.93 | 83.06 | 82.29 |
| 12-04 | VLCS | VLCS_E1_S2_CC4_MCC5_Entropy40 | 89.04 | 82.65 | 81.82 |
| 12-04 | TerraIncognita | Terra_E1_S05_CC1_MCC10_Entropy40 | 73.69 | 49.48 | 49.14 |
| 12-04 | TerraIncognita | Terra_E1_S05_CC1_MCC1_Entropy40 | 74.19 | 49.66 | 49.42 |
| 12-04 | TerraIncognita | Terra_E1_S05_CC1_MCC5_Entropy40 | 73.81 | 49.68 | 49.62 |
| 12-05 | VLCS | RD3 CL0.05 | 88.92 | 82.80 | 82.01 |
| 12-05 | TerraIncognita | CL0.10 | 74.28 | 50.00 | 49.88 |
| 12-05 | VLCS | MCC1_CL005 | 88.95 | 82.39 | 81.57 |
| 12-05 | VLCS | RD1_CL005 | 88.88 | 82.73 | 82.16 |
| 12-05 | VLCS | RD3_CL0 | 88.92 | 82.84 | 82.09 |
| 12-05 | TerraIncognita | CL005 | 74.34 | 49.90 | 49.96 |
| 12-05 | TerraIncognita | CL020 | 74.25 | 49.76 | 49.71 |
| 12-05 | TerraIncognita | MCC1_CL010 | 74.05 | 49.72 | 49.49 |
| 12-05 | PACS | Official DPLCLIP 16-token | 96.65 | 89.34 | 92.91 |
| 12-05 | VLCS | Official DPLCLIP 16-token | 83.17 | 80.60 | 79.72 |
| 12-05 | OfficeHome | Official DPLCLIP 16-token | 86.09 | 82.54 | 83.33 |
| 12-05 | TerraIncognita | Official DPLCLIP 16-token | 65.89 | 47.88 | 48.71 |

## Implementation and run records

The 4-token DPL run uses the previous modified prompt initialization. The 16-token runs use official DPLCLIP commit 53b1ff4456a8c27fbe8f0e03d8d2136ac85ccace.
The official-code launcher supplies a legacy timm import alias. The official training entry point disables model checkpoint saving. Metrics and selected steps were reconstructed from checkpoint evaluation logs.
Causal-decomposition experiments use the existing project implementation. Their per-run configs record RD, MCC, conditional covariance and contrastive weights.
Official DPL and causal-decomposition runs use their recorded framework-specific seed, split and evaluation behavior. See command.json, protocol.json, and config.json for each run.

The earlier 4-token VLCS attempt failed decoding a truncated image. Its dependent OfficeHome and Terra queues have no complete results.
A later VLCS DPL attempt was stopped at the user request to keep that experiment on the causal-decomposition implementation.
The official VLCS run passed its image-decode audit and completed all folds.
Startup failures and corrected attempts are included in the archived logs.

summary.json includes all four selected folds, selected steps, complete configurations when available, and original server log paths.
file-manifest.json records the source path and SHA-256 for every copied artifact.
