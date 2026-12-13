# OfficeHome 三随机种子结果

P4（A1）与 P8（A2）各完成 trial_seed=1、2、3 的四域实验，共24项结果。共同配置为 E1、S0.5、CondCov15、RD1、CL=0、MCC=0、LR=2e-5、Cosine、5001次更新、Check=300。

| 配置 | IID / Test In（%） | Test Out（%） |
|---|---:|---:|
| P4 | 85.0926 ± 0.1071 | 85.0993 ± 0.7465 |
| P8 | 85.1470 ± 0.0953 | 85.0061 ± 0.3957 |

先求每个种子的四域平均值，再计算三个种子的均值与样本标准差。各折 checkpoint 按最高 Source Val 选择，并列取最早，不按目标域最高准确率选步。

- [summary.json](summary.json)：三种子、逐域、四域均值及标准差。`seeds` 内准确率为0–1，`statistics_percent` 内为百分比。
- [folds.csv](folds.csv)：24项逐域指标、实际哈希种子及最佳step，准确率为0–1。
- [完整配置、训练日志、结果流与历史参考](../../officehome_prompt4_prompt8_seed23_gpu4_20261211/)：保留在同分支原目录，此处是 lgg 查看入口。
- [上传核验记录](upload_verification.json)。

注意：部分运行的实际 workers、额外梯度诊断设置曾按指令调整；请以原始 results.jsonl 的 args/hparams 为准，不能把所有运行描述为完全一致的执行配置。
