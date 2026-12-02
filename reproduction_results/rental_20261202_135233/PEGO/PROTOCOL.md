# PEGO 运行协议

第三个方法由用户确认使用 PEGO。基础仓库 https://github.com/JudgingH/PEGO ，官方 commit 为 fb8700b4b92b0db168e1fb56b54d1631026c4f11。当前租用服务器复现 checkout commit、工作区状态及原始变更见 provenance.json 和 raw/reproduction_commit.txt。

官方与当前协议的配置差异、精度兼容补丁均以 raw/protocol.json 和 raw/official_compatibility_and_logging.patch 为准。采用 ViT-B/16、Adam lr=0.0005、常数 LR、weight_decay=0、LoRA rank=4，PACS 2 组 LoRA，其余 4 组。正交损失系数 0.001。每源域 batch=32，总 96，实际训练/评估 workers 各 8。保持官方 FP16 前向与梯度以及 Adam 前的 FP32 转换，训练增强和 ImageNet normalization。

官方脚本 seed/trial_seed=0 改为当前主线的 trial_seed=1 和逐折哈希 seed，使用已有样本清单，训练/评估 RNG 隔离。输入 cast 到视觉卷积权重 dtype 解决上游直接调用 visual 的类型不匹配。evalmode=all 提供 train_in，source-only 选模采用最早最大 train_out，正式 IID=test_in。eval_batch_size=128，5001 次更新，checkpoint 每 200 步和最后一步，SWAD 关闭。

异常导入日志来自启动辅助脚本 queue.py 遮蔽 Python 标准库 queue。另一项 smoke 异常为 FP32 输入与 FP16 权重类型不匹配。两份失败日志和后续通过的短测均保留。本快照只提取结果，未对实验作修改。正在运行的正式 fold 日志中 optimizer_updates 被训练器按 checkpoint 区间取平均，报告中的实际更新数采用 step_metrics.jsonl 的整数记录。
