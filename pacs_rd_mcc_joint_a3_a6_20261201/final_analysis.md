# PACS RD and MCC joint constraints

All scores use the earliest checkpoint with maximum source validation accuracy. Differences are in percentage points.

| Case | IID (%) | Test Out (%) | ΔIID vs RD-only | ΔIID vs MCC-only | E RD/MCC cosine | E conflict rate | Joint/E CE norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A0 | 96.9123 | 97.0593 | -0.0999 | -0.2166 | N/A | N/A | N/A |
| A1 | 97.0122 | 97.0388 | +0.0000 | -0.1167 | N/A | N/A | N/A |
| A2 | 97.1289 | 97.2083 | +0.1167 | +0.0000 | N/A | N/A | N/A |
| A3 | 97.0036 | 97.0490 | -0.0086 | -0.1253 | 0.0160 | 0.3627 | 1.6166 |
| A4 | 97.0898 | 97.2083 | +0.0776 | -0.0391 | 0.0142 | 0.3725 | 1.3047 |
| A5 | 96.9420 | 97.0809 | -0.0703 | -0.1870 | 0.0124 | 0.3971 | 1.8586 |
| A6 | 96.9420 | 97.1446 | -0.0703 | -0.1870 | 0.0115 | 0.3775 | 2.2434 |

## Matched comparisons

- A3 → A5, IID -0.0617 pp and Test Out +0.0318 pp.
- A5 → A6, IID +0.0000 pp and Test Out +0.0637 pp.
- A4 → A5, IID -0.1479 pp and Test Out -0.1274 pp.
- Highest joint iid: A4 (97.0898%). Δ vs A1 +0.0776 pp, Δ vs A2 -0.0391 pp.
- Highest joint test_out: A4 (97.2083%). Δ vs A1 +0.1695 pp, Δ vs A2 +0.0000 pp.

## Gradient and performance trends

- Four-configuration correlation with IID for rd_mcc_cosine_mean: +0.612.
- Four-configuration correlation with IID for rd_mcc_conflict_rate: -0.539.
- Four-configuration correlation with IID for joint_to_e_cls_mean: -0.905.
- Four-configuration correlation with IID for joint_to_decomposition_mean: -0.910.

A3 → A5 → A6 varies RD at MCC=20. A4 → A5 varies MCC at RD=1. The conflict rate counts negative RD/MCC cosines among defined observations. Joint-to-E-CE and joint-to-decomposition norms describe the strength of the extra constraint. The comparisons are descriptive at one trial seed.

See folds_comparison.csv and each fold's gradient files for per-domain metrics and trajectories.
