# 租用服务器复现及随机线性头实验结果快照

快照窗口为 2026-12-02T13:40:18.713719+00:00 至 2026-12-02T13:40:21.092701+00:00，北京时间 2026-12-02 21:40:18–21:40:21。
方法包含 DPL、SPG、PEGO 和 CausalRandomLinear。所有准确率在统一表中转换为百分数，原始文件保留原单位。
运行中的文件按枚举时长度读取。这是只读时间窗口快照，各文件并非同一瞬间写入。原始日志可能包含尚未写完的末行。

## 数据集正式成绩与进度

| method | dataset | trial_seed | completed_folds | active_or_incomplete_folds | status | mean_IID | mean_test_in | mean_test_out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DPL | PACS | 1 | 0 | 0 | incomplete | — | — | — |
| DPL | VLCS | 1 | 1 | 1 | incomplete | — | — | — |
| DPL | OfficeHome | 1 | 0 | 0 | incomplete | — | — | — |
| DPL | TerraIncognita | 1 | 0 | 0 | incomplete | — | — | — |
| SPG | PACS | 1 | 0 | 0 | incomplete | — | — | — |
| SPG | PACS | 2 | 0 | 0 | incomplete | — | — | — |
| SPG | PACS | 3 | 0 | 0 | incomplete | — | — | — |
| SPG | VLCS | 1 | 0 | 1 | incomplete | — | — | — |
| SPG | VLCS | 2 | 0 | 0 | incomplete | — | — | — |
| SPG | VLCS | 3 | 0 | 0 | incomplete | — | — | — |
| SPG | OfficeHome | 1 | 0 | 0 | incomplete | — | — | — |
| SPG | OfficeHome | 2 | 0 | 0 | incomplete | — | — | — |
| SPG | OfficeHome | 3 | 0 | 0 | incomplete | — | — | — |
| SPG | TerraIncognita | 1 | 0 | 0 | incomplete | — | — | — |
| SPG | TerraIncognita | 2 | 0 | 0 | incomplete | — | — | — |
| SPG | TerraIncognita | 3 | 0 | 0 | incomplete | — | — | — |
| PEGO | PACS | 1 | 4 | 0 | complete | 95.9781 | 95.9781 | 95.7938 |
| PEGO | VLCS | 1 | 4 | 0 | complete | 83.9869 | 83.9869 | 82.3080 |
| PEGO | OfficeHome | 1 | 1 | 1 | incomplete | — | — | — |
| PEGO | TerraIncognita | 1 | 0 | 0 | incomplete | — | — | — |
| CausalRandomLinear | PACS | 1 | 3 | 1 | incomplete | — | — | — |
| CausalRandomLinear | VLCS | 1 | 0 | 0 | incomplete | — | — | — |
| CausalRandomLinear | OfficeHome | 1 | 0 | 0 | incomplete | — | — | — |
| CausalRandomLinear | TerraIncognita | 1 | 0 | 0 | incomplete | — | — | — |

只有同一个 trial_seed 的四折全部完成才计算数据集均值。当前阶段生成的源域提示和短测不计作完整目标域复现。CausalRandomLinear 独立于三个论文方法统计。

## 各目标域截至快照时的成绩

| method | dataset | trial_seed | target_domain | status | source_val | IID | test_in | test_out | best_step | optimizer_updates | total_updates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DPL | PACS | 1 | art_painting | pending | — | — | — | — | — | — | 5001 |
| DPL | PACS | 1 | cartoon | pending | — | — | — | — | — | — | 5001 |
| DPL | PACS | 1 | photo | pending | — | — | — | — | — | — | 5001 |
| DPL | PACS | 1 | sketch | pending | — | — | — | — | — | — | 5001 |
| DPL | VLCS | 1 | CALTECH | complete | 86.4198 | 99.9117 | 99.9117 | 99.6466 | 3900 | 5001 | 5001 |
| DPL | VLCS | 1 | LABELME | running | 92.5233 | 69.6941 | 69.6941 | 67.2316 | 2100 | 4672 | 5001 |
| DPL | VLCS | 1 | PASCAL | pending | — | — | — | — | — | — | 5001 |
| DPL | VLCS | 1 | SUN | pending | — | — | — | — | — | — | 5001 |
| DPL | OfficeHome | 1 | Art | pending | — | — | — | — | — | — | 5001 |
| DPL | OfficeHome | 1 | Clipart | pending | — | — | — | — | — | — | 5001 |
| DPL | OfficeHome | 1 | Product | pending | — | — | — | — | — | — | 5001 |
| DPL | OfficeHome | 1 | RealWorld | pending | — | — | — | — | — | — | 5001 |
| DPL | TerraIncognita | 1 | L100 | pending | — | — | — | — | — | — | 5001 |
| DPL | TerraIncognita | 1 | L38 | pending | — | — | — | — | — | — | 5001 |
| DPL | TerraIncognita | 1 | L43 | pending | — | — | — | — | — | — | 5001 |
| DPL | TerraIncognita | 1 | L46 | pending | — | — | — | — | — | — | 5001 |
| SPG | PACS | 1 | art_painting | pending | — | — | — | — | — | — | — |
| SPG | PACS | 1 | cartoon | pending | — | — | — | — | — | — | — |
| SPG | PACS | 1 | photo | pending | — | — | — | — | — | — | — |
| SPG | PACS | 1 | sketch | pending | — | — | — | — | — | — | — |
| SPG | PACS | 2 | art_painting | pending | — | — | — | — | — | — | — |
| SPG | PACS | 2 | cartoon | pending | — | — | — | — | — | — | — |
| SPG | PACS | 2 | photo | pending | — | — | — | — | — | — | — |
| SPG | PACS | 2 | sketch | pending | — | — | — | — | — | — | — |
| SPG | PACS | 3 | art_painting | pending | — | — | — | — | — | — | — |
| SPG | PACS | 3 | cartoon | pending | — | — | — | — | — | — | — |
| SPG | PACS | 3 | photo | pending | — | — | — | — | — | — | — |
| SPG | PACS | 3 | sketch | pending | — | — | — | — | — | — | — |
| SPG | VLCS | 1 | CALTECH | stage2_running_or_incomplete | 76.9435 | — | — | — | — | 1817 | 16240 |
| SPG | VLCS | 1 | LABELME | pending | — | — | — | — | — | — | — |
| SPG | VLCS | 1 | PASCAL | pending | — | — | — | — | — | — | — |
| SPG | VLCS | 1 | SUN | pending | — | — | — | — | — | — | — |
| SPG | VLCS | 2 | CALTECH | pending | — | — | — | — | — | — | — |
| SPG | VLCS | 2 | LABELME | pending | — | — | — | — | — | — | — |
| SPG | VLCS | 2 | PASCAL | pending | — | — | — | — | — | — | — |
| SPG | VLCS | 2 | SUN | pending | — | — | — | — | — | — | — |
| SPG | VLCS | 3 | CALTECH | pending | — | — | — | — | — | — | — |
| SPG | VLCS | 3 | LABELME | pending | — | — | — | — | — | — | — |
| SPG | VLCS | 3 | PASCAL | pending | — | — | — | — | — | — | — |
| SPG | VLCS | 3 | SUN | pending | — | — | — | — | — | — | — |
| SPG | OfficeHome | 1 | Art | pending | — | — | — | — | — | — | — |
| SPG | OfficeHome | 1 | Clipart | pending | — | — | — | — | — | — | — |
| SPG | OfficeHome | 1 | Product | pending | — | — | — | — | — | — | — |
| SPG | OfficeHome | 1 | RealWorld | pending | — | — | — | — | — | — | — |
| SPG | OfficeHome | 2 | Art | pending | — | — | — | — | — | — | — |
| SPG | OfficeHome | 2 | Clipart | pending | — | — | — | — | — | — | — |
| SPG | OfficeHome | 2 | Product | pending | — | — | — | — | — | — | — |
| SPG | OfficeHome | 2 | RealWorld | pending | — | — | — | — | — | — | — |
| SPG | OfficeHome | 3 | Art | pending | — | — | — | — | — | — | — |
| SPG | OfficeHome | 3 | Clipart | pending | — | — | — | — | — | — | — |
| SPG | OfficeHome | 3 | Product | pending | — | — | — | — | — | — | — |
| SPG | OfficeHome | 3 | RealWorld | pending | — | — | — | — | — | — | — |
| SPG | TerraIncognita | 1 | L100 | pending | — | — | — | — | — | — | — |
| SPG | TerraIncognita | 1 | L38 | pending | — | — | — | — | — | — | — |
| SPG | TerraIncognita | 1 | L43 | pending | — | — | — | — | — | — | — |
| SPG | TerraIncognita | 1 | L46 | pending | — | — | — | — | — | — | — |
| SPG | TerraIncognita | 2 | L100 | pending | — | — | — | — | — | — | — |
| SPG | TerraIncognita | 2 | L38 | pending | — | — | — | — | — | — | — |
| SPG | TerraIncognita | 2 | L43 | pending | — | — | — | — | — | — | — |
| SPG | TerraIncognita | 2 | L46 | pending | — | — | — | — | — | — | — |
| SPG | TerraIncognita | 3 | L100 | pending | — | — | — | — | — | — | — |
| SPG | TerraIncognita | 3 | L38 | pending | — | — | — | — | — | — | — |
| SPG | TerraIncognita | 3 | L43 | pending | — | — | — | — | — | — | — |
| SPG | TerraIncognita | 3 | L46 | pending | — | — | — | — | — | — | — |
| PEGO | PACS | 1 | art_painting | complete | 99.1781 | 97.0714 | 97.0714 | 96.8215 | 4200 | 5001 | 5001 |
| PEGO | PACS | 1 | cartoon | complete | 98.9912 | 98.3475 | 98.3475 | 97.8632 | 2800 | 5001 | 5001 |
| PEGO | PACS | 1 | photo | complete | 98.7350 | 99.6257 | 99.6257 | 99.7006 | 3200 | 5001 | 5001 |
| PEGO | PACS | 1 | sketch | complete | 99.7761 | 88.8677 | 88.8677 | 88.7898 | 2600 | 5001 | 5001 |
| PEGO | VLCS | 1 | CALTECH | complete | 88.4069 | 97.1731 | 97.1731 | 96.4664 | 1200 | 5001 | 5001 |
| PEGO | VLCS | 1 | LABELME | complete | 94.9555 | 69.8824 | 69.8824 | 68.3616 | 1600 | 5001 | 5001 |
| PEGO | VLCS | 1 | PASCAL | complete | 91.1658 | 85.1907 | 85.1907 | 81.6296 | 800 | 5001 | 5001 |
| PEGO | VLCS | 1 | SUN | complete | 91.9665 | 83.7014 | 83.7014 | 82.7744 | 1200 | 5001 | 5001 |
| PEGO | OfficeHome | 1 | Art | complete | 90.0945 | 83.4706 | 83.4706 | 87.0103 | 4000 | 5001 | 5001 |
| PEGO | OfficeHome | 1 | Clipart | running | 93.0309 | 74.0550 | 74.0550 | 71.8213 | 1200 | 2394 | 5001 |
| PEGO | OfficeHome | 1 | Product | pending | — | — | — | — | — | — | 5001 |
| PEGO | OfficeHome | 1 | RealWorld | pending | — | — | — | — | — | — | 5001 |
| PEGO | TerraIncognita | 1 | L100 | pending | — | — | — | — | — | — | 5001 |
| PEGO | TerraIncognita | 1 | L38 | pending | — | — | — | — | — | — | 5001 |
| PEGO | TerraIncognita | 1 | L43 | pending | — | — | — | — | — | — | 5001 |
| PEGO | TerraIncognita | 1 | L46 | pending | — | — | — | — | — | — | 5001 |
| CausalRandomLinear | PACS | 1 | art_painting | complete | 97.2387 | 97.3154 | 97.3154 | 97.7995 | 3600 | 5001 | 5001 |
| CausalRandomLinear | PACS | 1 | cartoon | complete | 96.9828 | 98.9339 | 98.9339 | 99.1453 | 4500 | 5001 | 5001 |
| CausalRandomLinear | PACS | 1 | photo | complete | 97.1214 | 99.7754 | 99.7754 | 99.1018 | 3000 | 5001 | 5001 |
| CausalRandomLinear | PACS | 1 | sketch | running | 99.3400 | 89.7901 | 89.7901 | 89.2994 | 2700 | 3838 | 5001 |
| CausalRandomLinear | VLCS | 1 | CALTECH | pending | — | — | — | — | — | — | 5001 |
| CausalRandomLinear | VLCS | 1 | LABELME | pending | — | — | — | — | — | — | 5001 |
| CausalRandomLinear | VLCS | 1 | PASCAL | pending | — | — | — | — | — | — | 5001 |
| CausalRandomLinear | VLCS | 1 | SUN | pending | — | — | — | — | — | — | 5001 |
| CausalRandomLinear | OfficeHome | 1 | Art | pending | — | — | — | — | — | — | 5001 |
| CausalRandomLinear | OfficeHome | 1 | Clipart | pending | — | — | — | — | — | — | 5001 |
| CausalRandomLinear | OfficeHome | 1 | Product | pending | — | — | — | — | — | — | 5001 |
| CausalRandomLinear | OfficeHome | 1 | RealWorld | pending | — | — | — | — | — | — | 5001 |
| CausalRandomLinear | TerraIncognita | 1 | L100 | pending | — | — | — | — | — | — | 5000 |
| CausalRandomLinear | TerraIncognita | 1 | L38 | pending | — | — | — | — | — | — | 5000 |
| CausalRandomLinear | TerraIncognita | 1 | L43 | pending | — | — | — | — | — | — | 5000 |
| CausalRandomLinear | TerraIncognita | 1 | L46 | pending | — | — | — | — | — | — | 5000 |

运行中数值是截至快照时源域验证选出的 checkpoint 对应指标。空白代表尚未运行或指标未记录，零与空白含义不同。SPG 逐阶段的更新次数见 stage1_progress.csv，正式第二阶段采用 70 epoch，第一阶段每源域 50 epoch。

## 指标与协议

- DPL 与 PEGO 的 source_val 为三个源域 out 验证准确率的等权平均。IID 为同一源域验证所选 checkpoint 的目标域 test_in。
- test_in、test_out 分别为目标域约 80%、20% 的划分。SPG 后续评估会记录 test_in、test_out、IID，当前旧进程结束后由补评任务追加 target_metrics.json，未产生的指标留空。
- SPG 的 Stage1 分别学习三个源域提示，Stage2 训练 CGAN。Stage1 验证指标只描述该源域，不能填入目标域复现结果。
- fold_summary.csv 保留 trial_seed 与实际训练哈希种子，完整划分和逐域 split_seed/hash 参数见各方法 manifests、config 和 split_check。
- DPL 为 trial_seed=1，官方 ViT-B/16、SGD 0.001、每源域 32、5001 updates、每 300 步评估，采用论文公式补丁。补丁改变公开仓库交叉熵行为，详细记录见 DPL/PROTOCOL.md。
- PEGO 为 trial_seed=1，Adam 0.0005、每源域 32、5001 updates、每 200 步评估。实际配置和兼容差异见 PEGO/raw/protocol.json。
- SPG 计划 trial_seed=1,2,3，各阶段保留官方训练器，当前适配为主线划分和源域宏平均选模。每批总量为 32，非每源域 32。详细覆盖项见 SPG/PROTOCOL.md。

## 异常及指标缺失

| method | status | cause | log_path |
| --- | --- | --- | --- |
| PEGO | historical_failure_later_retry_succeeded | ImportError: cannot import name 'OUT' from partially initialized module 'audit_data' (most likely due to a circular import) (/root/autodl-tmp/pego_official_trial1_20261202/reproduction/audit_data.py) | PEGO/raw/controller.import_failure.log |
| PEGO | historical_failure_later_retry_succeeded | RuntimeError: Input type (torch.cuda.FloatTensor) and weight type (torch.cuda.HalfTensor) should be the same | PEGO/raw/smoke/PACS_env0.dtype_failure.log |
| PEGO | historical_failure_later_retry_succeeded | ImportError: cannot import name 'trainer' from 'domainbed' (/root/autodl-tmp/outputs/dpl_eq6_vlcs_first_trial1_20261202/upstream/domainbed/__init__.py) | PEGO/raw/smoke/PACS_env0.import_failure.log |
| CausalRandomLinear | failure_record_requires_review | RuntimeError: PACS smoke failed; see /root/autodl-tmp/outputs/causal_random_linear_trial1_20261202/smoke/PACS.console.log / RuntimeError: OfficeHome smoke failed; see /root/autodl-tmp/outputs/causal_random_linear_trial1_20261202/smoke/OfficeHome.console.log / RuntimeError: PACS/1 failed, see /root/autodl-tmp/outputs/causal_random_linear_trial1_20261202/formal/PACS/env1/attempt_001.console.log | CausalRandomLinear/raw/controller.log |
| CausalRandomLinear | failure_record_requires_review | AssertionError: ('PACS', 0, 'in order') | CausalRandomLinear/raw/formal/PACS/env1/attempt_001.console.log |
| CausalRandomLinear | failure_record_requires_review | AssertionError: cipt_use_contrastive / AssertionError | CausalRandomLinear/raw/smoke/OfficeHome.console.log |
| CausalRandomLinear | failure_record_requires_review | ValueError: Evaluation visual caching requires the single-view fixed CLIP transform | CausalRandomLinear/raw/smoke/PACS.console.log |
| DPL | intentional_patch | Official 3K CE replaced by per-domain K-way CE following paper Eq.(6)-(7); this is a modified official implementation. | DPL/raw/paper_eq6_loss.patch |
| PEGO | reporting_caveat | Checkpoint optimizer_updates is interval-averaged. Current count and step in this report come from step_metrics.jsonl. | PEGO/raw/formal/PACS/env0/attempt_001/step_metrics.jsonl |
| SPG | missing_metrics | Historical reporting gap fixed for future runs and pending post-completion supplement; formal fold still running. | SPG/raw |

PEGO 保留了 queue.py 遮蔽标准库、跨 DomainBed 包解析错误两项导入失败，以及 FP32 输入/FP16 卷积权重不匹配失败日志。后续 smoke_passed 和正在运行的正式折提供重试证据。

## 原始文件与来源

- [DPL](DPL/) · [SPG](SPG/) · [PEGO](PEGO/) · [CausalRandomLinear](CausalRandomLinear/)
- [数据集 CSV](dataset_summary.csv) · [逐折 CSV](fold_summary.csv) · [Checkpoint CSV](checkpoint_metrics.csv) · [异常 CSV](anomalies.csv)
- [各正式/短测/恢复任务的当前步数和预算](execution_progress.csv)
- snapshot_manifest.json 记录每份原始文件的服务器路径、字节数、修改时间和 SHA256。payload_checksums.json 覆盖本次上传全部文件。
- 原始文件范围包含最新实验的正式、短测、恢复测试和失败记录。未打包模型权重、TensorBoard 二进制、数据集、依赖、缓存及其他实验目录。
