# DPL PACS Token2 fixed training seed0, trial_seed0

GPU0 LR7.5e-4; GPU1 LR5e-4. Four targets each. Native official DPLCLIP algorithm and split logic retained. Workers8 via launcher-only override; batch32, evalbatch64, SGD constant LR,5001 updates/check300. Select highest mean source holdout accuracy, earliest ties. Summary metrics are percentages; partial folds excluded from means. Official source unmodified. Archives include all logs, effective configs, actual LR records and official split indices; no model weights or datasets.
