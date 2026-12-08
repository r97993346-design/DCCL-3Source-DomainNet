# VLCS two-stage search: stopped snapshot

Status: stopped by user; training and controller processes confirmed exited.

Completed folds: 23; interrupted folds: 1.
Complete Stage1 LabelMe/SUN combinations: 11; complete Stage2 four-domain combinations: 0.

Model selection and ranking use Source Val only. Two-domain means are diagnostic, not full four-domain VLCS scores.

| Config | Source Val % | IID % | Test Out % |
| --- | ---: | ---: | ---: |
| LR3e-05_P8_RD3 | 91.4972 | 73.1456 | 71.2950 |
| LR2.5e-05_P8_RD1 | 91.2234 | 73.0806 | 71.2950 |
| LR2.5e-05_P8_RD3 | 91.2167 | 73.0761 | 71.3712 |
| LR2.5e-05_P8_RD0.2 | 91.2107 | 73.0571 | 70.9721 |
| LR4e-05_P8_RD1 | 91.1801 | 72.5004 | 70.9901 |
| LR4e-05_P16_RD0.2 | 91.0957 | 72.6247 | 71.9361 |
| LR3e-05_P16_RD3 | 91.0629 | 71.2971 | 70.6134 |
| LR2.5e-05_P16_RD0.2 | 91.0622 | 72.6337 | 71.6133 |
| LR3e-05_P16_RD0.2 | 91.0474 | 73.1826 | 72.4473 |
| LR2.5e-05_P16_RD3 | 91.0181 | 71.3083 | 70.2144 |
| LR4e-05_P16_RD1 | 90.9268 | 73.3818 | 71.7837 |

Download `results_snapshot.tar.gz` for the complete current configs, logs, gradients, results and database snapshots. Individual CSV/JSON summaries and SQLite backups are also included here.
Interrupted folds are retained and excluded from completed-combination rankings. A RUNNING trial in a preserved SQLite database records its interrupted state; it does not indicate a live process.
Archive SHA-256: 170eb2bc0b4d4e8aed3e52bb1575e2ba3f48780ac79e15edd2897722536fed82
