# DPL 运行协议

官方基础仓库 https://github.com/shogi880/DPLCLIP ，基础 commit 为 53b1ff4456a8c27fbe8f0e03d8d2136ac85ccace。
本次采用论文 Eq.(6)-(7) 的逐域 K 类 CE 补丁。公开源码原本把三域提示拼成 3K 列，却让所有标签索引第一组。当前补丁改变训练目标，必须连同 raw/paper_eq6_loss.patch 引用。此配置与未修改官方源码的实验有区别。

数据样本、类别映射和划分使用当前主线导出的清单。每源域保留独立 batch=32，更新总 batch=96。train_seed 采用主线逐折哈希，split_seed 为 seed_hash(trial_seed, domain_index)。
CLIP 图文编码器冻结，MLP 为 3 层、宽 512、dropout 0.1，域提示 16 token。SGD lr=0.001，momentum=0.1，weight_decay=0，常数 LR。5001 次更新，checkpoint 每 300 步及最后一步。

评估沿用官方随机、不放回、batch=64、保留尾批的持续加载器，官方 predict 按当前批次平均提示。外部适配隔离训练/评估 RNG，数据 workers=0，并保存 MLP/优化器状态支持恢复。选模采用源域 out 等权平均的最早最大值，IID 报告对应 test_in。完整配置见 raw/formal 和 raw/smoke 下 config.json。
