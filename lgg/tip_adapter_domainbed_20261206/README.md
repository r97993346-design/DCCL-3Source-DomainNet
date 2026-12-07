# Tip-Adapter / Tip-Adapter-F：已核验结果汇总

已完成 96/96 项方法–目标域–种子结果，最后完成于北京时间 2026-12-07 01:21。此目录上传的是断连前从郑州服务器下载的真实 CSV 汇总。

- `all_results.csv`：96 项结果，包含 Source Val、Test In、Test Out、选步、alpha/beta、缓存规模等。
- `dataset_by_trial.csv`：每种方法、每个数据集、每个种子的四域均值。
- `dataset_mean_std.csv`：先求每个种子的四域均值，再求三个种子的均值和样本标准差。CSV 准确率使用 0–1 单位，展示为百分比时乘 100。
- `TIP_ADAPTER_DOMAINBED.md`：已实施的迁移协议及与官方少样本配置的差异。
- `publication_manifest.json`：源文件校验值、代码版本、上传范围和缺失项。

论文指标是 source-only validation 选模对应的 Test Out。这里是全源域 DomainBed 协议结果，不是官方 16-shot 成绩。

**上传范围限制**：郑州服务器目前不可达，逐折原始配置、训练日志和资源记录尚未同步。本目录不能视为完整原始实验归档。没有上传模型权重或大型特征缓存。
