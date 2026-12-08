# School server live results

Updated 2026-12-08T10:46:33.854513 Asia/Shanghai.

Selected metrics use the highest mean source holdout accuracy, with earliest ties.
Accuracies in snapshot.json are fractions. Tables below use percentages.
LabelMe/SUN diagnostic runs cover only two domains; their means are not complete four-domain VLCS scores.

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
| vlcs_rd_weak_search_20261206 | W5_RD0.2 | 4/4 | 88.7902 | 83.0884 | 82.0882 |
| vlcs_lr_prompt_check100_20261207_130147 | A1_LR1e-5_P4 | 2/4 | pending | pending | pending |
| vlcs_lr_prompt_check100_20261207_130147 | A2_LR2e-5_P8 | 0/4 | pending | pending | pending |
| vlcs_lr_prompt_check100_20261207_130147 | A3_LR1e-5_P8 | 0/4 | pending | pending | pending |
| pacs_seed_check_prompt_trial0_20261207_132326 | A1_fixed0_check100_P4 | 4/4 | 98.6511 | 96.8448 | 97.4985 |
| pacs_seed_check_prompt_trial0_20261207_132326 | A2_fixed0_check300_P4 | 0/4 | pending | pending | pending |
| pacs_seed_check_prompt_trial0_20261207_132326 | A3_hash_trial0_check100_P4 | 0/4 | pending | pending | pending |
| pacs_seed_check_prompt_trial0_20261207_132326 | A4_hash_trial0_check100_P8 | 0/4 | pending | pending | pending |
| oh_prompt_check_fixedseed_search_20261207 | A1_P8_check300_hash | 4/4 | 89.4573 | 85.0403 | 85.4535 |
| oh_prompt_check_fixedseed_search_20261207 | A2_P16_check300_hash | 4/4 | 89.4561 | 84.8869 | 85.3772 |
| oh_prompt_check_fixedseed_search_20261207 | A3_P4_check100_hash | 0/4 | pending | pending | pending |
| oh_prompt_check_fixedseed_search_20261207 | A4_P4_check300_fixed0 | 0/4 | pending | pending | pending |
| vlcs_labelme_sun_lr_diagnostic_20261207_152845 | A1_LR3e-5_cosine_P8 | 2/2 | 91.2827 | 72.9798 | 70.9901 |
| vlcs_labelme_sun_lr_diagnostic_20261207_152845 | A2_LR4e-5_cosine_P8 | 2/2 | 91.3057 | 73.1993 | 71.8420 |
| vlcs_labelme_sun_lr_diagnostic_20261207_152845 | A3_LR2e-5_cosine_P16 | 2/2 | 91.1504 | 72.3715 | 71.4474 |
| pacs_prompt8_lr_search_trial1_20261207_153847 | A1_LR2e-5_P8 | 4/4 | 98.7128 | 96.8132 | 96.8554 |
| pacs_prompt8_lr_search_trial1_20261207_153847 | A2_LR3e-5_P8 | 4/4 | 98.7498 | 96.8955 | 97.0197 |
| pacs_prompt4_lr3e5_trial1_20261207_210614 | P4_LR3e-5 | 4/4 | 98.7030 | 96.9983 | 97.0379 |
| oh_lr_prompt_joint_search_20261207 | A1_LR2.5e-5_P8 | 4/4 | 89.6527 | 85.0348 | 85.5406 |
| oh_lr_prompt_joint_search_20261207 | A2_LR2.5e-5_P16 | 4/4 | 89.6334 | 84.8664 | 85.3142 |
| oh_lr_prompt_joint_search_20261207 | A3_LR3e-5_P8 | 4/4 | 89.8193 | 84.5903 | 85.4160 |
| oh_lr_prompt_joint_search_20261207 | A4_LR3e-5_P16 | 4/4 | 89.7631 | 84.7652 | 85.1777 |
| terra_rd_lr_prompt_10groups_20261207_221321 | A01_RD1.5_LR2e-05_P4 | 4/4 | 74.2877 | 50.4124 | 50.3138 |
| terra_rd_lr_prompt_10groups_20261207_221321 | A02_RD1_LR2.5e-05_P4 | 4/4 | 74.9924 | 50.2224 | 50.2189 |
| terra_rd_lr_prompt_10groups_20261207_221321 | A03_RD1_LR2.5e-05_P8 | 4/4 | 75.2738 | 49.1332 | 49.1715 |
| terra_rd_lr_prompt_10groups_20261207_221321 | A04_RD1_LR2.5e-05_P16 | 4/4 | 75.3140 | 48.9562 | 48.8444 |
| terra_rd_lr_prompt_10groups_20261207_221321 | A05_RD1_LR3e-05_P4 | 4/4 | 75.5169 | 50.0092 | 50.0325 |
| terra_rd_lr_prompt_10groups_20261207_221321 | A06_RD1_LR3e-05_P8 | 0/4 | pending | pending | pending |
| terra_rd_lr_prompt_10groups_20261207_221321 | A07_RD1_LR3e-05_P16 | 0/4 | pending | pending | pending |
| terra_rd_lr_prompt_10groups_20261207_221321 | A08_RD1_LR4e-05_P4 | 0/4 | pending | pending | pending |
| terra_rd_lr_prompt_10groups_20261207_221321 | A09_RD1_LR4e-05_P8 | 0/4 | pending | pending | pending |
| terra_rd_lr_prompt_10groups_20261207_221321 | A10_RD1_LR4e-05_P16 | 0/4 | pending | pending | pending |
| vlcs_optuna_lr_prompt_rd_twostage_20261208_101947 | C01_LR2.5e-05_P8_RD0.2 | 0/4 | pending | pending | pending |
| vlcs_optuna_lr_prompt_rd_twostage_20261208_101947 | C02_LR2.5e-05_P8_RD1 | 0/4 | pending | pending | pending |
| vlcs_optuna_lr_prompt_rd_twostage_20261208_101947 | C03_LR2.5e-05_P8_RD3 | 0/4 | pending | pending | pending |
| vlcs_optuna_lr_prompt_rd_twostage_20261208_101947 | C04_LR2.5e-05_P16_RD0.2 | 0/4 | pending | pending | pending |
| vlcs_optuna_lr_prompt_rd_twostage_20261208_101947 | C05_LR2.5e-05_P16_RD1 | 0/4 | pending | pending | pending |
| vlcs_optuna_lr_prompt_rd_twostage_20261208_101947 | C06_LR2.5e-05_P16_RD3 | 0/4 | pending | pending | pending |
| vlcs_optuna_lr_prompt_rd_twostage_20261208_101947 | C07_LR3e-05_P8_RD0.2 | 0/4 | pending | pending | pending |
| vlcs_optuna_lr_prompt_rd_twostage_20261208_101947 | C08_LR3e-05_P8_RD1 | 0/4 | pending | pending | pending |
| vlcs_optuna_lr_prompt_rd_twostage_20261208_101947 | C09_LR3e-05_P8_RD3 | 0/4 | pending | pending | pending |
| vlcs_optuna_lr_prompt_rd_twostage_20261208_101947 | C10_LR3e-05_P16_RD0.2 | 0/4 | pending | pending | pending |
| vlcs_optuna_lr_prompt_rd_twostage_20261208_101947 | C11_LR3e-05_P16_RD1 | 0/4 | pending | pending | pending |
| vlcs_optuna_lr_prompt_rd_twostage_20261208_101947 | C12_LR3e-05_P16_RD3 | 0/4 | pending | pending | pending |
| vlcs_optuna_lr_prompt_rd_twostage_20261208_101947 | C13_LR4e-05_P8_RD0.2 | 0/4 | pending | pending | pending |
| vlcs_optuna_lr_prompt_rd_twostage_20261208_101947 | C14_LR4e-05_P8_RD1 | 0/4 | pending | pending | pending |
| vlcs_optuna_lr_prompt_rd_twostage_20261208_101947 | C15_LR4e-05_P8_RD3 | 0/4 | pending | pending | pending |
| vlcs_optuna_lr_prompt_rd_twostage_20261208_101947 | C16_LR4e-05_P16_RD0.2 | 0/4 | pending | pending | pending |
| vlcs_optuna_lr_prompt_rd_twostage_20261208_101947 | C17_LR4e-05_P16_RD1 | 0/4 | pending | pending | pending |
| vlcs_optuna_lr_prompt_rd_twostage_20261208_101947 | C18_LR4e-05_P16_RD3 | 0/4 | pending | pending | pending |

snapshot.json records actual configs, per-checkpoint metrics, selected steps, partial folds and queue states.
logs-configs-gradients.tar.gz contains complete copied logs, configs, gradient diagnostics, commands, summaries and interrupted attempts.
Archive SHA-256 3aae39de542662d5dc5c952b5b7aaf76bd2f9905b1d2d330aaf37183151a6891.

The resumed PACS seed3 experiment preserves its completed Art/Cartoon/Photo folds and reruns only the interrupted Sketch fold.
Historical comparisons retain the configuration caveats documented in each run's plan.json.
VLCS LR/prompt runs use check100; historical 83.0699% baseline used check300. Comparisons are descriptive, not strictly controlled.

## VLCS two-stage Optuna

Ranked by Source Val only. Stage1 uses LabelMe/SUN; Stage2 uses all four domains.

| Study | Trial | LR | Prompt | RD | Source Val % | IID % | Test Out % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |

The archive includes consistent SQLite database backups, CSV/JSON leaderboards, all logs and diagnostics.
