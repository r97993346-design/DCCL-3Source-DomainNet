#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="/home/hooasia/lgg/projects/dplclip-upstream-53b1ff4:${PYTHONPATH:-}"
cd /media/hooasia/data/outputs/dpl_official_pacs_vlcs_20261205_022701
echo 'Starting T2_LR2e-3/env1'
while [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -le 10240 ]; do
    sleep 60
done
/home/hooasia/miniconda3/envs/dccl/bin/python -u /media/hooasia/data/outputs/dpl_official_pacs_vlcs_20261205_022701/train_official.py --algorithm DPLCLIP --dataset PACS --data_dir /home/hooasia/lgg/data/repro_dccl_data --test_envs 1 --trial_seed 1 --seed 699580622 --hparams_seed 0 --steps 5001 --checkpoint_freq 300 --holdout_fraction 0.2 --uda_holdout_fraction 0 --task domain_generalization --hparams '{"backbone": "clip", "clip_backbone": "ViT-B/16", "num_domain_tokens": 2, "lr": 0.002}' --output_dir /media/hooasia/data/outputs/dpl_pacs_t2_full_20261210_164458/T2_LR2e-3/env1 --skip_model_save 2>&1 | tee /media/hooasia/data/outputs/dpl_pacs_t2_full_20261210_164458/T2_LR2e-3/env1/console.log
cd /media/hooasia/data/outputs/dpl_official_pacs_vlcs_20261205_022701
echo 'Starting T2_LR2e-3/env2'
while [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -le 10240 ]; do
    sleep 60
done
/home/hooasia/miniconda3/envs/dccl/bin/python -u /media/hooasia/data/outputs/dpl_official_pacs_vlcs_20261205_022701/train_official.py --algorithm DPLCLIP --dataset PACS --data_dir /home/hooasia/lgg/data/repro_dccl_data --test_envs 2 --trial_seed 1 --seed 2050791029 --hparams_seed 0 --steps 5001 --checkpoint_freq 300 --holdout_fraction 0.2 --uda_holdout_fraction 0 --task domain_generalization --hparams '{"backbone": "clip", "clip_backbone": "ViT-B/16", "num_domain_tokens": 2, "lr": 0.002}' --output_dir /media/hooasia/data/outputs/dpl_pacs_t2_full_20261210_164458/T2_LR2e-3/env2 --skip_model_save 2>&1 | tee /media/hooasia/data/outputs/dpl_pacs_t2_full_20261210_164458/T2_LR2e-3/env2/console.log
cd /media/hooasia/data/outputs/dpl_official_pacs_vlcs_20261205_022701
echo 'Starting T2_LR2e-3/env3'
while [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -le 10240 ]; do
    sleep 60
done
/home/hooasia/miniconda3/envs/dccl/bin/python -u /media/hooasia/data/outputs/dpl_official_pacs_vlcs_20261205_022701/train_official.py --algorithm DPLCLIP --dataset PACS --data_dir /home/hooasia/lgg/data/repro_dccl_data --test_envs 3 --trial_seed 1 --seed 1719788005 --hparams_seed 0 --steps 5001 --checkpoint_freq 300 --holdout_fraction 0.2 --uda_holdout_fraction 0 --task domain_generalization --hparams '{"backbone": "clip", "clip_backbone": "ViT-B/16", "num_domain_tokens": 2, "lr": 0.002}' --output_dir /media/hooasia/data/outputs/dpl_pacs_t2_full_20261210_164458/T2_LR2e-3/env3 --skip_model_save 2>&1 | tee /media/hooasia/data/outputs/dpl_pacs_t2_full_20261210_164458/T2_LR2e-3/env3/console.log
