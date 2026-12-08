from common import *
import subprocess
attempt=Path(sys.argv[1]);case=sys.argv[2];fold=int(sys.argv[3]);start=time.time()
write_json(attempt/"wrapper.json",dict(wrapper_pid=os.getpid(),started_at=start))
command=[sys.executable,"-B","-u",str(Path(__file__).with_name("observe.py")),str(attempt),f"{PLAN['dataset']}_{case}_trial1_fold{fold}",str(ROOT/case/"config.json"),"--dataset",PLAN["dataset"],"--algorithm","CIPTDCCL","--data_dir","/home/hooasia/lgg/data/repro_dccl_data","--cipt_clip_path","/home/hooasia/.cache/clip/ViT-B-16.pt","--test_envs",str(fold),"--trial_seed","1","--hparams_seed","0","--source_sampling","domain_balanced","--steps",str(STEPS),"--checkpoint_freq",str(PLAN["check"]),"--batch_size","32","--num_workers","4","--eval_num_workers","0","--holdout_fraction","0.2","--deterministic","--source_only_selection","--evalmode","all","--aug","0.0","--model_save","0","--cipt_cache_eval_visual","--output_root",str(attempt/"raw")]
write_json(attempt/"command.json",command)
env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(PLAN["gpu"]),CUDA_DEVICE_ORDER="PCI_BUS_ID",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",PYTHONPATH=str(CODE),PYTHONDONTWRITEBYTECODE="1",PROMPT_LR_TARGET_FOLD=str(fold))
with (attempt/"console.log").open("x") as log:
    child=subprocess.Popen(command,cwd=CODE,env=env,stdout=log,stderr=subprocess.STDOUT)
    write_json(attempt/"running.json",dict(wrapper_pid=os.getpid(),pid=child.pid,started_at=start))
    rc=child.wait()
write_json(attempt/"exit.json",dict(returncode=rc,elapsed_seconds=time.time()-start,finished_at=time.time()))
raise SystemExit(rc if rc>=0 else 128-rc)
