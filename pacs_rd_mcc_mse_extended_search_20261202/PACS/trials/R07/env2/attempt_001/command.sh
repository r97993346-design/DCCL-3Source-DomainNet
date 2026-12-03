#!/bin/bash
start=$(date +%s)
rc=0
(cd /media/hooasia/data/pacs_rd_mcc_mse_extended_search_20261202-code/DCCL/DCCL && /home/hooasia/miniconda3/envs/dccl/bin/python -B -u scripts/pacs_extended/instrument.py /media/hooasia/data/outputs/pacs_rd_mcc_mse_extended_search_20261202/PACS/trials/R07/env2/attempt_001/learning_rates.jsonl PACS_trial2_fold2 /media/hooasia/data/outputs/pacs_rd_mcc_mse_extended_search_20261202/PACS/trials/R07/config.json --test_envs 2 --dataset PACS --data_dir /home/hooasia/lgg/data/repro_dccl_data --cipt_clip_path /home/hooasia/.cache/clip/ViT-B-16.pt --batch_size 32 --deterministic --source_only_selection --output_root /media/hooasia/data/outputs/pacs_rd_mcc_mse_extended_search_20261202/PACS/trials/R07/env2/attempt_001/raw --algorithm CIPTDCCL --source_sampling domain_balanced --steps 5001 --checkpoint_freq 300 --trial_seed 1 --hparams_seed 0 --holdout_fraction 0.2 --aug 0.0 --evalmode all --num_workers 4 --eval_num_workers 0 --model_save 0 --cipt_cache_eval_visual) || rc=$?
end=$(date +%s)
printf "%s\n" "$((end-start))" > elapsed_seconds.tmp
mv elapsed_seconds.tmp elapsed_seconds
printf "%s\n" "$rc" > exit_code.tmp
mv exit_code.tmp exit_code
exit "$rc"
