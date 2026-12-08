# School server live results

Updated 2026-12-08T16:09:12.427102 Asia/Shanghai.

Selected metrics use the highest mean source holdout accuracy, with earliest ties.
Accuracies in snapshot.json are fractions. Tables below use percentages.
LabelMe/SUN diagnostic runs cover only two domains; their means are not complete four-domain VLCS scores.

| Run | Case | Completed folds | Source Val % | IID / Test In % | Test Out % |
| --- | --- | ---: | ---: | ---: | ---: |
| pacs_r05_short_prompt_20261208 | A1_P3 | 1/4 | pending | pending | pending |
| pacs_r05_short_prompt_20261208 | A2_P2 | 0/4 | pending | pending | pending |

snapshot.json records actual configs, per-checkpoint metrics, selected steps, partial folds and queue states.
logs-configs-gradients.tar.gz contains complete copied logs, configs, gradient diagnostics, commands, summaries and interrupted attempts.
Archive SHA-256 20d7a78be4cd7919a468daec41e12d70eef98f161b6ba83e5cc8ef744af26b92.

The resumed PACS seed3 experiment preserves its completed Art/Cartoon/Photo folds and reruns only the interrupted Sketch fold.
Historical comparisons retain the configuration caveats documented in each run's plan.json.
VLCS LR/prompt runs use check100; historical 83.0699% baseline used check300. Comparisons are descriptive, not strictly controlled.
