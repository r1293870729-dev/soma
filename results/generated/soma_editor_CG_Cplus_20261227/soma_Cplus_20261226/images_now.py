"""Do image work early on one secondary Metal lane. Reuse the locked C/C+ runner."""
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
os.environ.update(REQUIRE_MPS="1", PYTHONDONTWRITEBYTECODE="1")
import supervise as queue

LOG = HERE / "logs"
PLAN = queue.P
SOURCES = PLAN["sources"][2:]
LOCK = LOG / "images.lock"
def mark(state, **fields):
    queue.record("images", state, **fields)

def home(f, s):
    return HERE / "runs" / f"{f}_{s}" / "attention"

def prefix_only(f, s):
    from worker import lock_state, read, sha
    import prefix
    assert f in SOURCES and s in PLAN["seeds"]
    assert lock_state() == read(HERE / "policy_lock.json")
    h = home(f, s)
    h.mkdir(parents=True, exist_ok=True)
    with (h / "prefix.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for n in (128, 600):
            prefix.run(f, s, "attention", n)
            rec = read(h / f"prefix{n}.json")
            assert rec["device"] == "mps" and rec["sha"] == sha(h / f"prefix{n}.pt")
            assert [z["t"] for z in rec["rows"]] == list(range(1, n+1))
        assert lock_state() == read(HERE / "policy_lock.json")

def room():
    # Read-only query, never simulate pressure. Only gate starting another job.
    try:
        out = subprocess.check_output(["/usr/bin/memory_pressure","-Q"], text=True,timeout=8)
        return int(re.search(r"free percentage:\s*(\d+)%",out).group(1))
    except (OSError, AttributeError, ValueError, subprocess.SubprocessError):
        return None

def early(f, s, case):
    while True:
        prior = queue.data(queue.OLD/"logs"/"gpu.json")
        primary = queue.data(LOG/"gpu.json")
        if (primary.get("status") != "waiting" or prior.get("status") != "running"
                or prior.get("index",0) >= prior.get("of",0)
                or time.time()-prior.get("updated",0)>240):
            mark("handoff",reason="main_lane")
            return False
        if shutil.disk_usage(HERE).free < 12 * 1024**3:
            mark("handoff",reason="disk")
            return False
        percent=room()
        if percent is None:
            mark("handoff",reason="memory_query")
            return False
        if percent>=25:
            return True
        mark("pause",source=f,seed=s,case=case,available=percent)
        time.sleep(45)

def work():
    os.nice(5)
    todo = [(f,s) for s in PLAN["seeds"] for f in SOURCES]
    for f,s in todo:
        if not early(f,s,"prefix"):
            return
        with (LOG/"prefix_images.log").open("a") as logfile:
            proc=subprocess.Popen([sys.executable,"-B","-u",__file__,"prefix",f,str(s)],
                                  stdin=subprocess.DEVNULL,stdout=logfile,stderr=logfile)
            while True:
                mark("prefix",source=f,seed=s,case="prefix",worker=proc.pid)
                try:
                    code=proc.wait(timeout=5)
                    break
                except subprocess.TimeoutExpired:
                    pass
            if code:
                raise RuntimeError(f"prefix {f} {s}, exit {code}")
    # Same order as supervise.lane. It skips saved groups and waits on worker.lock
    # if the old queue finishes during an active job.
    from audit import verify_file
    for f,s in todo:
        for case in PLAN["main"]:
            if not early(f,s,case):
                return
            if not queue.run_job("images",f,s,case):
                raise RuntimeError(f"group {f} {s} {case} failed")
            verify_file(home(f,s)/case/"result.json",True)
    mark("done",errors=[])

def launch():
    with LOCK.open("a") as h:
        try:
            fcntl.flock(h,fcntl.LOCK_NB|fcntl.LOCK_EX)
        except BlockingIOError:
            print("Already scheduled",queue.data(LOG/"images.json"))
            return
    with (LOG/"images.log").open("a") as out:
        proc=subprocess.Popen(["/usr/bin/caffeinate","-s",sys.executable,"-B","-u",__file__,"queue"],
                              stdin=subprocess.DEVNULL,stdout=out,stderr=out,start_new_session=True)
    time.sleep(3)
    if proc.poll() is not None and proc.returncode:
        raise RuntimeError("see logs/images.log")
    print("Image lane",proc.pid,queue.data(LOG/"images.json"))

if __name__=="__main__":
    if sys.argv[1:]==["launch"]:
        launch()
    elif sys.argv[1:]==["queue"]:
        with LOCK.open("a") as h:
            fcntl.flock(h,fcntl.LOCK_NB|fcntl.LOCK_EX)
            try:
                work()
            except Exception as exc:
                mark("failed",reason=str(exc))
                traceback.print_exc()
                raise
    elif len(sys.argv)==4 and sys.argv[1]=="prefix":
        prefix_only(sys.argv[2],int(sys.argv[3]))
    else:
        raise SystemExit("Usage: python images_now.py launch")
