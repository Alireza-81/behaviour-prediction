"""Give each model a fresh GPU process, preserve finished cells, and run independent stages after recoverable failures."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from central_em_storage_manager import DEFAULT, PLAN, read, store

HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEFAULT)
    p.add_argument("--download-missing",action="store_true")
    p.add_argument("--manage-storage",action="store_true")
    p.add_argument("--backfill",action="store_true")
    p.add_argument("--one-pass",action="store_true")
    args=p.parse_args()
    root=args.root
    logs=root/"logs"
    logs.mkdir(parents=True,exist_ok=True)
    plan=read(PLAN)
    flags=[flag for key,flag in (("download_missing","--download-missing"),("manage_storage","--manage-storage"))
           if getattr(args,key)]
    path=root/"queue-supervisor.json"
    with (root/".supervisor.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=read(path) if path.exists() else dict(attempts={},completed=[])
        def report(phase,**fields):
            state.update(phase=phase,pid=os.getpid(),updated_unix=time.time(),**fields)
            store(path,state)
        def execute(name,script,arguments):
            log=logs/(name.replace("/","-")+".log")
            report("running",active=name,log=str(log))
            with log.open("a") as out:
                now=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
                print(f"\n{name} {now}",file=out,flush=True)
                result=subprocess.run([sys.executable,"-u",str(HERE/script),*map(str,arguments)],stdout=out,stderr=subprocess.STDOUT)
            state["attempts"].setdefault(name,[]).append(dict(started_at=now,returncode=result.returncode))
            if result.returncode==0 and name not in state["completed"]:state["completed"].append(name)
            report("advance",active=name,returncode=result.returncode)
            return result.returncode==0
        report("waiting_for_current_capture",active=None)
        with (root/".gpu.lock").open("a") as gpu:
            fcntl.flock(gpu,fcntl.LOCK_EX)
        while True:
            ext="replay-200"
            for model,rec in plan["models"].items():
                possible=[c for c in plan["datasets"] if c not in rec["archived"]]
                left=[c for c in possible if not (root/model/c/"capture-complete.json").exists()]
                while left:
                    name=f"gpu/{model}"
                    ok=execute(name,"run_central_em_study.py",["gpu","--root",root,"--models",model,"--datasets",*left,
                               "--restart-incomplete",*flags])
                    if ok:break
                    # If one cell fails, keep other corpora moving. Family-wide load failures move to the next family.
                    failed=read(root/"gpu-status.json")
                    bad=failed.get("dataset")
                    if failed.get("model")!=model or bad not in left:break
                    left=[c for c in left if c!=bad and not (root/model/c/"capture-complete.json").exists()]
                if model=="llama8_base" and ext not in state["completed"]:
                    execute(ext,"central_em_long_horizon.py",["--root",root])
                if args.backfill:
                    task=f"backfill/{model}"
                    if task not in state["completed"]:
                        execute(task,"backfill_central_em_features.py",["--model",model,"--root",root,*flags])
            missing=[f"{m}/{c}" for m,rec in plan["models"].items() for c in plan["datasets"]
                     if c not in rec["archived"] and not (root/m/c/"capture-complete.json").exists()]
            extras=[t for t in [ext,*([f"backfill/{m}" for m in plan["models"]] if args.backfill else [])]
                    if t not in state["completed"]]
            if not missing and not extras:
                report("complete",active=None,pending=[])
                return
            report("retry_wait",active=None,pending=missing+extras)
            if args.one_pass:raise SystemExit(1)
            time.sleep(1800)


if __name__=="__main__":
    main()
