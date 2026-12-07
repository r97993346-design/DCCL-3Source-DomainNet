# School server live results

Updated 2026-12-07T12:48:18.996709 Asia/Shanghai.

Selected metrics use the highest mean source holdout accuracy, with earliest ties.
Accuracies in snapshot.json are fractions. Tables below use percentages.

| Run | Case | Completed folds | Source Val % | IID / Test In % | Test Out % |
| --- | --- | ---: | ---: | ---: | ---: |
| pacs_rd3_seed23_cl025_mix075_20261206_185204 | A1 | 4/4 | 98.3082 | 97.1674 | 96.2631 |
| pacs_rd3_seed23_cl025_mix075_20261206_185204 | A2 | 4/4 | 98.6032 | 97.0445 | 97.0208 |
| pacs_rd3_seed23_cl025_mix075_20261206_185204 | A3 | 4/4 | 98.6474 | 97.0421 | 97.0388 |
| oh_cc_refine_cl_search_20261206 | A1 | 4/4 | 89.3038 | 84.8510 | 86.0637 |
| oh_cc_refine_cl_search_20261206 | A2 | 4/4 | 89.2837 | 84.8544 | 85.8128 |
| oh_cc_refine_cl_search_20261206 | B1 | 4/4 | 89.4939 | 84.7863 | 85.6697 |
| oh_cc_refine_cl_search_20261206 | B2 | 4/4 | 89.5432 | 84.9090 | 85.9552 |
| oh_cc_refine_cl_search_20261206 | B3 | 2/4 | pending | pending | pending |
| vlcs_rd_weak_search_20261206 | W1_RD0.025 | 4/4 | 88.7716 | 83.0890 | 81.9840 |
| vlcs_rd_weak_search_20261206 | W2_RD0.05 | 4/4 | 88.7992 | 82.9195 | 81.8899 |
| vlcs_rd_weak_search_20261206 | W3_RD0.1 | 4/4 | 88.8463 | 83.0607 | 81.9470 |
| vlcs_rd_weak_search_20261206 | W4_RD0.15 | 4/4 | 88.8149 | 83.0604 | 81.9470 |
| vlcs_rd_weak_search_20261206 | W5_RD0.2 | 2/4 | pending | pending | pending |

snapshot.json records actual configs, per-checkpoint metrics, selected steps, partial folds and queue states.
logs-configs-gradients.tar.gz contains complete copied logs, configs, gradient diagnostics, commands, summaries and interrupted attempts.
Archive SHA-256 a50dbe8007176f691837462451fadcac48849a8a054fa0dd5940a36fa7691050.

The resumed PACS seed3 experiment preserves its completed Art/Cartoon/Photo folds and reruns only the interrupted Sketch fold.
Historical comparisons retain the configuration caveats documented in each run's plan.json.
