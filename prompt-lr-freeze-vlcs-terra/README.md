# School server live results

Updated 2026-12-08T17:46:05.552484 Asia/Shanghai.

Selected metrics use the highest mean source holdout accuracy, with earliest ties.
Accuracies in snapshot.json are fractions. Tables below use percentages.
LabelMe/SUN diagnostic runs cover only two domains; their means are not complete four-domain VLCS scores.

| Run | Case | Completed folds | Source Val % | IID / Test In % | Test Out % |
| --- | --- | ---: | ---: | ---: | ---: |
| prompt_lr_freeze_vlcs_terra_20261208/VLCS | V1 | 2/2 | 91.2692 | 72.9755 | 72.0841 |
| prompt_lr_freeze_vlcs_terra_20261208/VLCS | V2 | 0/2 | pending | pending | pending |
| prompt_lr_freeze_vlcs_terra_20261208/VLCS | V3 | 1/2 | pending | pending | pending |
| prompt_lr_freeze_vlcs_terra_20261208/VLCS | V4 | 0/2 | pending | pending | pending |
| prompt_lr_freeze_vlcs_terra_20261208/TerraIncognita | T1 | 4/4 | 73.9117 | 49.6938 | 49.4376 |
| prompt_lr_freeze_vlcs_terra_20261208/TerraIncognita | T2 | 0/4 | pending | pending | pending |
| prompt_lr_freeze_vlcs_terra_20261208/TerraIncognita | T3 | 0/4 | pending | pending | pending |
| prompt_lr_freeze_vlcs_terra_20261208/TerraIncognita | T4 | 0/4 | pending | pending | pending |

snapshot.json records actual configs, per-checkpoint metrics, selected steps, partial folds and queue states.
logs-configs-gradients.tar.gz contains complete copied logs, configs, gradient diagnostics, commands, summaries and interrupted attempts.
Archive SHA-256 9db6ae549c612fcf5d035d67d85ced5cf64d52fb7ce218c85269981f2bdd4df2.

VLCS covers LabelMe and SUN only; these two-domain means are not full VLCS results. TerraIncognita covers all four domains.
Historical comparisons retain the configuration caveats documented in each run's plan.json.
Both current queues use check300 and workers4. Historical diagnostics/workers differences are documented in the uploaded run files.
