# School server live results

Updated 2026-12-08T17:31:26.277911 Asia/Shanghai.

Selected metrics use the highest mean source holdout accuracy, with earliest ties.
Accuracies in snapshot.json are fractions. Tables below use percentages.
LabelMe/SUN diagnostic runs cover only two domains; their means are not complete four-domain VLCS scores.

| Run | Case | Completed folds | Source Val % | IID / Test In % | Test Out % |
| --- | --- | ---: | ---: | ---: | ---: |
| pacs_r05_short_prompt_20261208 | A1_P3 | 4/4 | 98.6576 | 96.9254 | 96.9242 |
| pacs_r05_short_prompt_20261208 | A2_P2 | 0/4 | pending | pending | pending |

snapshot.json records actual configs, per-checkpoint metrics, selected steps, partial folds and queue states.
logs-configs-gradients.tar.gz contains complete copied logs, configs, gradient diagnostics, commands, summaries and interrupted attempts.
Archive SHA-256 8977eaa374ff694420e03ff6454dd1aa11161ac8f83fb4424067aab965700fc2.

The resumed PACS seed3 experiment preserves its completed Art/Cartoon/Photo folds and reruns only the interrupted Sketch fold.
Historical comparisons retain the configuration caveats documented in each run's plan.json.
VLCS LR/prompt runs use check100; historical 83.0699% baseline used check300. Comparisons are descriptive, not strictly controlled.
