# School server live results

Updated 2026-12-08T22:11:18.326824 Asia/Shanghai.

Selected metrics use the highest mean source holdout accuracy, with earliest ties.
Accuracies in snapshot.json are fractions. Tables below use percentages.
LabelMe/SUN diagnostic runs cover only two domains; their means are not complete four-domain VLCS scores.

| Run | Case | Completed folds | Source Val % | IID / Test In % | Test Out % |
| --- | --- | ---: | ---: | ---: | ---: |
| oh_prompt4_lr_search_20261208 | A1_LR2.5e-5_P4 | 2/4 | pending | pending | pending |
| oh_prompt4_lr_search_20261208 | A2_LR3e-5_P4 | 0/4 | pending | pending | pending |

snapshot.json records actual configs, per-checkpoint metrics, selected steps, partial folds and queue states.
logs-configs-gradients.tar.gz contains complete copied logs, configs, gradient diagnostics, commands, summaries and interrupted attempts.
Archive SHA-256 85c798dc7384300ea5f65450d3979c0c10d289d7c28974b962a5a0ed91d3231e.

OfficeHome Prompt4 LR2.5e-5 then LR3e-5; four domains per case.
Historical comparisons retain the configuration caveats documented in each run's plan.json.
Current OfficeHome uses check300 and workers8; historical OH used workers4. Native model, splits and source-only selection are unchanged.
