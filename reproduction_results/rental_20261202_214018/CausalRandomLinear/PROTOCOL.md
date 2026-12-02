# 随机线性头因果分解实验
随机初始化 nn.Linear(512,C) 分类头。配置和自研模型对照见 raw/protocol.json、raw/RUN_INFO.txt、raw/reference/。该实验独立于三个论文方法统计。
源域验证选模，IID=test_in。训练预算、cosine 调度、每源域32的采样和逐折哈希seed由各数据集 reference 配置继承，实际配置及更新日志见 raw/formal。
PACS 第二折旧 attempt 因元数据构造固定目标域0，与当前目标域1的索引顺序不匹配而失败。修正保留在 dummy_fold_fix.patch，失败 attempt_001 和后续 attempt_003 均保存。当前状态见 status.json。
