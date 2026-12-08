# School server live results

Updated 2026-12-08T22:05:44.921941 Asia/Shanghai.

Selected metrics use the highest mean source holdout accuracy, with earliest ties.
Accuracies in snapshot.json are fractions. Tables below use percentages.
LabelMe/SUN diagnostic runs cover only two domains; their means are not complete four-domain VLCS scores.

| Run | Case | Completed folds | Source Val % | IID / Test In % | Test Out % |
| --- | --- | ---: | ---: | ---: | ---: |
| oh_prompt4_lr_search_20261208 | A1_LR2.5e-5_P4 | 2/4 | pending | pending | pending |
| oh_prompt4_lr_search_20261208 | A2_LR3e-5_P4 | 0/4 | pending | pending | pending |

snapshot.json records actual configs, per-checkpoint metrics, selected steps, partial folds and queue states.
logs-configs-gradients.tar.gz contains complete copied logs, configs, gradient diagnostics, commands, summaries and interrupted attempts.
Archive SHA-256 166e9a262c392a4a5b7fb0aa608680ae76f29ee3fe575fbb08b0e06a453ff3bd.

OfficeHome Prompt4 LR2.5e-5 then LR3e-5; four domains per case.
Historical comparisons retain the configuration caveats documented in each run's plan.json.
Current OfficeHome uses check300 and workers8; historical OH used workers4. Native model, splits and source-only selection are unchanged.
