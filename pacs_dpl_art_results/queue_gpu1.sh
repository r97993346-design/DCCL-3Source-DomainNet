#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="/home/hooasia/lgg/projects/dplclip-upstream-53b1ff4:${PYTHONPATH:-}"
cd /media/hooasia/data/outputs/dpl_official_pacs_vlcs_20261205_022701
echo 'Starting D4_T16_LR7.5e-4'
while [ "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -le 10240 ]; do
    sleep 60
done
/home/hooasia/miniconda3/envs/dccl/bin/python -u /media/hooasia/data/outputs/dpl_official_pacs_vlcs_20261205_022701/train_official.py --algorithm DPLCLIP --dataset PACS --data_dir /home/hooasia/lgg/data/repro_dccl_data --test_envs 0 --trial_seed 1 --seed 645949434 --hparams_seed 0 --steps 5001 --checkpoint_freq 300 --holdout_fraction 0.2 --uda_holdout_fraction 0 --task domain_generalization --hparams '{"backbone": "clip", "clip_backbone": "ViT-B/16", "num_domain_tokens": 16, "lr": 0.00075}' --output_dir /media/hooasia/data/outputs/dpl_pacs_art_search_20261210_143553/D4_T16_LR7.5e-4/env0 --skip_model_save 2>&1 | tee /media/hooasia/data/outputs/dpl_pacs_art_search_20261210_143553/D4_T16_LR7.5e-4/env0/console.log
echo 'Starting D5_T16_LR1.5e-3'
while [ "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -le 10240 ]; do
    sleep 60
done
/home/hooasia/miniconda3/envs/dccl/bin/python -u /media/hooasia/data/outputs/dpl_official_pacs_vlcs_20261205_022701/train_official.py --algorithm DPLCLIP --dataset PACS --data_dir /home/hooasia/lgg/data/repro_dccl_data --test_envs 0 --trial_seed 1 --seed 645949434 --hparams_seed 0 --steps 5001 --checkpoint_freq 300 --holdout_fraction 0.2 --uda_holdout_fraction 0 --task domain_generalization --hparams '{"backbone": "clip", "clip_backbone": "ViT-B/16", "num_domain_tokens": 16, "lr": 0.0015}' --output_dir /media/hooasia/data/outputs/dpl_pacs_art_search_20261210_143553/D5_T16_LR1.5e-3/env0 --skip_model_save 2>&1 | tee /media/hooasia/data/outputs/dpl_pacs_art_search_20261210_143553/D5_T16_LR1.5e-3/env0/console.log
echo 'Starting D6_T2_LR1e-3'
while [ "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -le 10240 ]; do
    sleep 60
done
/home/hooasia/miniconda3/envs/dccl/bin/python -u /media/hooasia/data/outputs/dpl_official_pacs_vlcs_20261205_022701/train_official.py --algorithm DPLCLIP --dataset PACS --data_dir /home/hooasia/lgg/data/repro_dccl_data --test_envs 0 --trial_seed 1 --seed 645949434 --hparams_seed 0 --steps 5001 --checkpoint_freq 300 --holdout_fraction 0.2 --uda_holdout_fraction 0 --task domain_generalization --hparams '{"backbone": "clip", "clip_backbone": "ViT-B/16", "num_domain_tokens": 2, "lr": 0.001}' --output_dir /media/hooasia/data/outputs/dpl_pacs_art_search_20261210_143553/D6_T2_LR1e-3/env0 --skip_model_save 2>&1 | tee /media/hooasia/data/outputs/dpl_pacs_art_search_20261210_143553/D6_T2_LR1e-3/env0/console.log
