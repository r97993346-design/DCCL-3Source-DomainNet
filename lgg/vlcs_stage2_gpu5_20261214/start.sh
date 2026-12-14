export CUDA_VISIBLE_DEVICES=5 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/ai/lgg/projects/vlcs_stage2_96ca53a/DCCL/DCCL
exec ~/lgg/envs/lgg/bin/python -B -u run.py >> controller.log 2>&1
