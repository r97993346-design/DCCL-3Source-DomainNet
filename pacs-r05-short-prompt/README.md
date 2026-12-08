# School server live results

Updated 2026-12-08T16:37:55.374860 Asia/Shanghai.

Selected metrics use the highest mean source holdout accuracy, with earliest ties.
Accuracies in snapshot.json are fractions. Tables below use percentages.
LabelMe/SUN diagnostic runs cover only two domains; their means are not complete four-domain VLCS scores.

| Run | Case | Completed folds | Source Val % | IID / Test In % | Test Out % |
| --- | --- | ---: | ---: | ---: | ---: |
| pacs_r05_short_prompt_20261208 | A1_P3 | 2/4 | pending | pending | pending |
| pacs_r05_short_prompt_20261208 | A2_P2 | 0/4 | pending | pending | pending |

snapshot.json records actual configs, per-checkpoint metrics, selected steps, partial folds and queue states.
logs-configs-gradients.tar.gz contains complete copied logs, configs, gradient diagnostics, commands, summaries and interrupted attempts.
Archive SHA-256 c3680a0582c5080a4c06503e1ebb27131425b3b6501b8c7c953dc1a3411615ac.

The resumed PACS seed3 experiment preserves its completed Art/Cartoon/Photo folds and reruns only the interrupted Sketch fold.
Historical comparisons retain the configuration caveats documented in each run's plan.json.
VLCS LR/prompt runs use check100; historical 83.0699% baseline used check300. Comparisons are descriptive, not strictly controlled.
