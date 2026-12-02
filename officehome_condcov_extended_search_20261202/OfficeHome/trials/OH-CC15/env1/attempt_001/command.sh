#!/bin/bash
start=$(date +%s)
rc=0
(cd /media/hooasia/data/officehome_condcov_extended_search_20261202-code/DCCL/DCCL && /home/hooasia/miniconda3/envs/dccl/bin/python -B -u scripts/oh_condcov_search/instrument.py /media/hooasia/data/outputs/officehome_condcov_extended_search_20261202/OfficeHome/trials/OH-CC15/env1/attempt_001/learning_rates.jsonl OfficeHome_trial2_fold1 /media/hooasia/data/outputs/officehome_condcov_extended_search_20261202/OfficeHome/trials/OH-CC15/config.json --test_envs 1 --dataset OfficeHome --data_dir /home/hooasia/lgg/data/repro_dccl_data --cipt_clip_path /home/hooasia/.cache/clip/ViT-B-16.pt --batch_size 32 --deterministic --source_only_selection --output_root /media/hooasia/data/outputs/officehome_condcov_extended_search_20261202/OfficeHome/trials/OH-CC15/env1/attempt_001/raw --algorithm CIPTDCCL --source_sampling domain_balanced --steps 5001 --checkpoint_freq 300 --trial_seed 1 --hparams_seed 0 --holdout_fraction 0.2 --aug 0.0 --evalmode all --num_workers 4 --eval_num_workers 0 --model_save 0 --cipt_cache_eval_visual) || rc=$?
end=$(date +%s)
printf "%s\n" "$((end-start))" > elapsed_seconds.tmp
mv elapsed_seconds.tmp elapsed_seconds
printf "%s\n" "$rc" > exit_code.tmp
mv exit_code.tmp exit_code
exit "$rc"
