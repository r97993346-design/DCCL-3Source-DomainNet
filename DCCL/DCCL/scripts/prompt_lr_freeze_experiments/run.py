import os,sys
os.environ["PROMPT_LR_RUN_ROOT"]=sys.argv[1]
from common import *
from reports import refresh,event
import fcntl,subprocess,traceback
HERE=Path(__file__).resolve().parent
class FoldFailure(RuntimeError):pass
def status(state,**fields):write_json(ROOT/"state.json",dict(state=state,controller_pid=os.getpid(),updated_at=time.time(),**fields))
def group_progress(case,fold,attempt,running):
    status("RUNNING",case=case,fold=fold,pid=running.get("pid"),wrapper_pid=running.get("wrapper_pid"),attempt=str(attempt),log=str(attempt/"console.log"))
def gate(case,fold):
    while True:
        free=int(subprocess.check_output(["nvidia-smi","-i",str(PLAN["gpu"]),"--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip())*1024**2
        ram=int(next(l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:")))*1024
        if free>PLAN["threshold_gpu_free_bytes"] and ram>PLAN["threshold_ram_bytes"]:return
        status("WAITING_RESOURCES",case=case,fold=fold,free_gpu_bytes=free,available_ram_bytes=ram);time.sleep(30)
def run_fold(case,fold):
    verify_source();directory=ROOT/case/f"env{fold}";directory.mkdir(exist_ok=True);result_file=directory/"result.json"
    if result_file.exists():
        old=read_json(result_file);assert old["signature"]==signature(case,fold)
        result=result_for(Path(old["attempt"]),case,fold);print("REUSE_COMPLETED",case,fold,flush=True);return result
    attempts=sorted(directory.glob("attempt_[0-9]*"));attempt=None
    for candidate in reversed(attempts):
        if (candidate/"exit.json").exists() and read_json(candidate/"exit.json")["returncode"]==0:
            result=result_for(candidate,case,fold);write_json(result_file,result);return result
        running=read_json(candidate/"running.json") if (candidate/"running.json").exists() else {}
        wrapper=read_json(candidate/"wrapper.json") if (candidate/"wrapper.json").exists() else {}
        # Check both wrapper AND native child, preventing duplicate orphan training.
        wrapper_alive=wrapper.get("wrapper_pid") and alive(wrapper["wrapper_pid"],str(candidate))
        child_alive=running.get("pid") and alive(running["pid"],str(candidate))
        if wrapper_alive or child_alive:attempt=candidate;break
        if (candidate/"completion.json").exists():
            started=running.get("started_at",wrapper.get("started_at",time.time()))
            write_json(candidate/"exit.json",dict(returncode=0,elapsed_seconds=time.time()-started,recovered_completed_orphan=True))
            result=result_for(candidate,case,fold);write_json(result_file,result);return result
    if attempt is None:
        gate(case,fold);verify_source();attempt=directory/f"attempt_{len(attempts)+1:03d}";attempt.mkdir()
        write_json(attempt/"attempt.json",dict(signature=signature(case,fold),case=case,fold=fold))
        command=[sys.executable,"-B","-u",str(HERE/"execute_fold.py"),str(attempt),case,str(fold)]
        with (attempt/"wrapper.log").open("x") as log:process=subprocess.Popen(command,cwd=CODE,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write_json(attempt/"wrapper.json",dict(wrapper_pid=process.pid,started_at=time.time()))
    dead_since=None
    while not (attempt/"exit.json").exists():
        running=read_json(attempt/"running.json") if (attempt/"running.json").exists() else {};wrapper=read_json(attempt/"wrapper.json")
        group_progress(case,fold,attempt,running)
        wa=alive(wrapper["wrapper_pid"],str(attempt));ca=running.get("pid") and alive(running["pid"],str(attempt))
        if not wa and not ca:
            if (attempt/"completion.json").exists():
                write_json(attempt/"exit.json",dict(returncode=0,elapsed_seconds=time.time()-wrapper["started_at"],recovered_completed_orphan=True));break
            if dead_since is None:dead_since=time.time()
            elif time.time()-dead_since>15:raise FoldFailure("Native process disappeared without complete output: "+str(attempt))
        time.sleep(5)
    exit_info=read_json(attempt/"exit.json")
    if exit_info["returncode"]!=0:raise FoldFailure("Native training exit="+str(exit_info["returncode"])+"; see "+str(attempt/"console.log"))
    result=result_for(attempt,case,fold);write_json(result_file,result);return result
def main():
    lock=(ROOT/"execution.lock").open("a")
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print("Controller already active; did not alter status or start duplicate training",flush=True);return
    with lock:
        verify_source();failures=[];cases={};refresh()
        for case in PLAN["order"]:
            for fold in PLAN["folds"]:
                try:run_fold(case,fold)
                except Exception as exc:
                    error=dict(case=case,fold=fold,error=repr(exc),traceback=traceback.format_exc(),time=time.time())
                    failures.append(error);write_json(ROOT/case/f"env{fold}"/f"failure_{time.time_ns()}.json",error)
                    print(error["traceback"],flush=True);event("FOLD_FAILED",case)
                try:refresh()
                except Exception:print("REPORT_ERROR",traceback.format_exc(),flush=True)
            cases[case]="COMPLETE" if all((ROOT/case/f"env{i}"/"result.json").exists() for i in PLAN["folds"]) else "WITH_FAILURES"
            refresh();event("GROUP_COMPLETE" if cases[case]=="COMPLETE" else "GROUP_WITH_FAILURES",case)
        status("COMPLETE" if not failures else "FINISHED_WITH_FAILURES",cases=cases,failures=failures);event("QUEUE_FINISHED")
if __name__=="__main__":
    try:main()
    except Exception as e:
        status("FAILED",error=repr(e),traceback=traceback.format_exc(),resumable=True);event("CONTROLLER_ERROR");raise
