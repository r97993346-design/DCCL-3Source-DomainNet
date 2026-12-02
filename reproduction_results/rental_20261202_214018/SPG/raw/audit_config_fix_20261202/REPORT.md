# SPG 后续配置修正检查

论文第 5.1 节给出的 Stage 2 CGAN 基础学习率为 PACS/VLCS/TerraIncognita 0.002，OfficeHome 0.0002。官方 YAML 默认 0.002，train.py 的 --lr 默认 0.002 在 YAML 之后 reset_cfg，旧运行器又统一写入 0.002。修正只在 stage==2 且 dataset==OfficeHome 时赋值 0.0002。

96 组配置逐项比较全部通过。48 组 Stage1 配置完全一致，其余数据集 Stage2 一致。G/D 实际使用官方 AdamW，读取 cfg.OPTIM.LR。四轮 warmup 及首步 0.00001 保留。核查结果详见 configuration_checks.json 和 checks_passed.json。

后续 Stage2 完成训练后先恢复源域宏平均验证分数最高的 generator，再评估目标 out 和 in，记录 IID=test_in、test_out、source_val、best_epoch 和 checkpoint SHA256 到 complete.json 与 target_metrics.json。两次评估分别使用同一个评估入口 RNG 状态，结束后恢复 RNG。所有目标指标均在源域选模完成后产生。

当前 VLCS PID 55552 的已加载代码继续运行。为它配置了独立的 spg-pending-target-metrics 会话，等该折 complete.json 出现后，用同一最佳 generator 补评双划分，将结果记录到 target_metrics.json。已有 complete.json 中旧的 test_out 记录予以保留。官方 generator 存在随机噪声，单独补评的分数可能与先前记录不同，两个分数均可追溯。

原 Stage2 短测已完成 1 epoch、232 batch，G/D 各更新232次，冻结/梯度检查通过。新增双划分补评也已通过，目标 in=1132 张、out=283 张。此结果是短测评估，不能作为正式成绩。当前正式 Stage2 已进入第4轮。

原始源代码与主线数据清单及既有 Stage1 配置的 SHA256 均验证未变。修改集中于 SPG 运行器和本审计目录。runner_changes.patch 保存完整差异。
