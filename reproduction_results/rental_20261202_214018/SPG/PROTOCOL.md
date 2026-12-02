# SPG 运行协议

官方仓库 https://github.com/renytek13/Soft-Prompt-Generation 。运行协议文件声明基础 commit 为 fe128c0e1c7a143e49d4f78f8e853ac0ca58a7ad。租用服务器 official 目录由源码包展开，没有 .git，故本快照无法独立用 git rev-parse 证实这一声明。CPU 审计、effective.yaml、protocol.json 和 control_sha256.txt 保留于 raw。

当前计划覆盖 trial_seed=1,2,3，各四域留一域。Stage1 每个源域独立 CoOp 50 epoch，Stage2 CGAN 70 epoch。每个训练 batch 总量=32，RandomSampler 不放回、drop_last=True，并非三个源域各 32。Stage2 使用全部源域样本池。

配置继承官方 YAML 再应用运行器仿官方 CLI 的覆盖项。Stage2 OfficeHome LR=0.0002，其余数据集 LR=0.002。Stage1 LR=0.002，weight_decay=1e-4、warmup=4，ViT-B/16，Prompt 初始 a photo of a。Stage1 测试 batch=100，Stage2=1，具体优化器与调度见每个阶段 effective.yaml。
这相对于官方的原生数据组织，改为当前主线 80/20 清单和哈希 seed。Stage1 依据对应源域 out 选提示，Stage2 依据三个源域 out 的等权平均选 generator。当前源域验证、每个 epoch 的 checkpoint 与日志由适配器提供。目标域只在 Stage2 结束并恢复最佳 generator 后评估 out 划分。

后续运行器已补齐源域选模后的目标双划分评估，IID=test_in。当前运行中的旧进程完成后由独立补评任务追加 target_metrics.json。audit_config_fix_20261202 包含96组配置对照检查。Stage1 的 complete.json 表示某个源域提示学习完毕，不能当作完整目标域训练结束。当前并发调度记录于 raw/parallel_queue_state.json，保留原队列与并行队列日志。
