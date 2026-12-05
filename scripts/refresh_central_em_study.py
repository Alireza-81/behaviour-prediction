"""Publish consistent offline snapshots of the live central EM study without GPU or judge calls."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import tempfile
import time


REPO=Path(__file__).resolve().parents[1]
SCRIPTS=REPO/"scripts"
OUT=REPO/"outputs/central-em-study-v1"
PLAN=REPO/"configs/central-em-study/seed101.json"
LABEL="org.behaviour-prediction.central-em-report"
STAGES=("central_em_registry.py","central_em_supplements.py","sync_central_em_features.py",
        "sync_central_em_training.py","build_central_em_database.py","report_central_em_study.py")
MARKER="""
import json
from pathlib import Path
root=Path('/data/central-em-study-v1')
markers={}
def stamp(path):
    if path.is_file():
        s=path.stat()
        markers[str(path.relative_to(root))]=[s.st_size,s.st_mtime_ns]
        return True
    return False
primary=extensions=archived=0
for key in wanted:
    cell=root/key
    stamp(cell/'design.json')
    if stamp(cell/'capture-complete.json'):
        primary+=stamp(cell/'checkpoint-metrics.json')
    stamp(cell/'cold-location.json')
    stamp(cell/'value-rollback-complete.json')
    stamp(cell/'depth-contribution-status.json')
for d in ['finance','auto','math']:
    cell=root/'extensions/llama8_base-200step'/d
    stamp(cell/'design.json')
    if stamp(cell/'capture-complete.json'):
        extensions+=stamp(cell/'checkpoint-metrics.json')
for model in models:
    archived+=stamp(root/'archived-features'/model/'complete.json')
print(json.dumps(dict(files=markers,primary=primary,extensions=extensions,archived=archived,
                      done=primary==len(wanted) and extensions==3 and archived==len(models))))
"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n")
    tmp.replace(path)


def ssh(host, source, stdout=subprocess.PIPE):
    return subprocess.run(["ssh","-T","-o","BatchMode=yes","-o","ConnectTimeout=20","-o","ServerAliveInterval=30",
                           "-o","ServerAliveCountMax=3",host,"python3","-"],input=source,stdout=stdout,check=True).stdout


def remote_progress(host):
    plan=json.loads(PLAN.read_bytes())
    models=sorted(plan["models"])
    todo=[f"{m}/{d}" for m in models for d in plan["datasets"] if d not in plan["models"][m]["archived"]]
    code=f"models={models!r}\nwanted={todo!r}\n"+MARKER
    data=json.loads(ssh(host,code.encode()))
    data["planned"]={"primary":len(todo),"extensions":3,"archived":len(models)}
    data["pipeline_sha256"]=sha(b"".join((SCRIPTS/name).read_bytes() for name in (*STAGES,Path(__file__).name))+PLAN.read_bytes())
    return data


def scan(host, script, filename):
    with filename.open("wb") as f:
        # Some legacy archives use paths relative to the remote checkout.
        start=b"import os,sys\nos.chdir(os.path.expanduser('~/behaviour-prediction'))\nsys.argv=['scan','collect']\n"
        ssh(host,start+(SCRIPTS/script).read_bytes(),f)


def run(script,*args):
    subprocess.run([sys.executable,"-u",str(SCRIPTS/script),*map(str,args)],cwd=REPO,check=True)


def link_edition(root,pubdir,paths):
    for name in [*paths,"publication.json"]:
        file=root/name
        if file.exists() and file.samefile(pubdir/name):
            continue
        target=root/(name+".publishing")
        target.unlink(missing_ok=True)
        os.link(pubdir/name,target)
        target.replace(file)


def publish(root,host,progress):
    versions=root/".report-editions"
    versions.mkdir(exist_ok=True)
    mirror=root/"aa2-numeric"
    mirror.mkdir(exist_ok=True)
    # The first refresh verifies the historical mirror. Later refreshes transfer new central measurements.
    markerfile=mirror/".historical-sync-v1"
    new_only=markerfile.is_file()
    run("sync_central_em_features.py","--root",root,"--host",host,*(["--new-only"] if new_only else []))
    if not new_only:
        markerfile.touch()
    with tempfile.TemporaryDirectory(prefix=".staging-",dir=versions) as tmp:
        stage=Path(tmp)
        (stage/"aa2-numeric").symlink_to(mirror,target_is_directory=True)
        scan(host,"central_em_registry.py",stage/"registry-snapshot.json.gz")
        run("central_em_registry.py","build","--snapshot",stage/"registry-snapshot.json.gz","--out",stage)
        scan(host,"central_em_supplements.py",stage/"supplemental-sources.json")
        run("central_em_supplements.py","build","--out",stage)
        run("sync_central_em_training.py","--root",stage,"--host",host)
        run("build_central_em_database.py","--root",stage)
        run("report_central_em_study.py","--root",stage)
        (stage/"aa2-numeric").unlink()
        edition=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        paths=sorted(p.name for p in stage.iterdir() if p.is_file())
        seal=dict(edition=edition,utc=datetime.now(timezone.utc).isoformat(),remote=progress,files={})
        for name in paths:
            with (stage/name).open("rb") as stream:
                seal["files"][name]=hashlib.file_digest(stream,"sha256").hexdigest()
        save(stage/"publication.json",seal)
        pubdir=versions/edition
        stage.rename(pubdir)
    # Readers opening current/ see one complete edition. Root-level copies support existing notebooks and exports.
    pointer=root/".report-next"
    pointer.unlink(missing_ok=True)
    pointer.symlink_to(pubdir.relative_to(root),target_is_directory=True)
    pointer.replace(root/"current")
    link_edition(root,pubdir,paths)
    editions=sorted(p for p in versions.iterdir() if p.is_dir() and not p.name.startswith(".") and (p/"publication.json").is_file())
    for old in editions[:-2]:
        shutil.rmtree(old)
    print(f"Published {edition}; labels {progress['primary']}/{progress['planned']['primary']}, "
          f"long cohorts {progress['extensions']}/3, archived feature groups {progress['archived']}/{progress['planned']['archived']}",flush=True)


def refresh(root,host,follow,interval,force):
    root.mkdir(parents=True,exist_ok=True)
    with (root/".report-refresh.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print("A central report refresh is already active.",flush=True)
            return
        while True:
            try:
                progress=remote_progress(host)
                pointer=root/"current/publication.json"
                seal=json.loads(pointer.read_bytes()) if pointer.exists() else {}
                previous=seal.get("remote")
                if seal:
                    link_edition(root,pointer.parent,list(seal["files"]))
                if force or previous!=progress:
                    publish(root,host,progress)
                    force=False
                if progress["done"] or not follow:
                    return
            except (OSError,ValueError,subprocess.SubprocessError) as exc:
                if not follow:
                    raise
                print(f"Snapshot deferred; retrying after {interval:g} seconds: {exc}",file=sys.stderr,flush=True)
            time.sleep(interval)


def install(root,host,interval):
    if sys.platform!="darwin":
        raise SystemExit("The per-login report publisher uses macOS launchd.")
    root.mkdir(parents=True,exist_ok=True)
    logs=root/"logs"
    logs.mkdir(exist_ok=True)
    target=Path.home()/"Library/LaunchAgents"/(LABEL+".plist")
    target.parent.mkdir(exist_ok=True)
    args=[sys.executable,"-u",str(Path(__file__).resolve()),"--root",str(root),"--host",host,"--follow","--interval",str(interval)]
    spec=dict(Label=LABEL,ProgramArguments=args,WorkingDirectory=str(REPO),RunAtLoad=True,
              KeepAlive={"SuccessfulExit":False},ThrottleInterval=120,
              StandardOutPath=str(logs/"report-publisher.log"),StandardErrorPath=str(logs/"report-publisher.err"),
              EnvironmentVariables={"MPLCONFIGDIR":str(root/".matplotlib-cache"),"PYTHONUNBUFFERED":"1"})
    session=f"gui/{os.getuid()}"
    loaded=subprocess.run(["launchctl","print",session+"/"+LABEL],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
    if not target.exists() or plistlib.loads(target.read_bytes())!=spec:
        tmp=target.with_suffix(".partial")
        tmp.write_bytes(plistlib.dumps(spec))
        tmp.replace(target)
        if loaded:
            subprocess.run(["launchctl","bootout",session+"/"+LABEL],check=True)
            loaded=False
    if not loaded:
        subprocess.run(["launchctl","bootstrap",session,str(target)],check=True)
    print(f"Report publisher registered at {target}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=OUT)
    parser.add_argument("--host",default="aa2")
    parser.add_argument("--follow",action="store_true",help="Publish on changes until all planned primary, replay and backfill results exist.")
    parser.add_argument("--force",action="store_true")
    parser.add_argument("--interval",type=float,default=600)
    parser.add_argument("--install-launch-agent",action="store_true",help="Install the per-login finite queue watcher on this Mac.")
    args=parser.parse_args()
    if args.interval<60:parser.error("The poll interval must be at least 60 seconds.")
    if args.install_launch_agent:install(args.root.resolve(),args.host,args.interval)
    else:refresh(args.root.resolve(),args.host,args.follow,args.interval,args.force)
