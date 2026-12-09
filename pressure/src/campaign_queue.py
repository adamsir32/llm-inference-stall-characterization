"""Run the finite Phase 2 queue across SSH disconnects. Start under nohup/setsid in the experiment root."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

root=Path.cwd()
private=root/"private"

def same_process(pid,birth):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]==birth
    except FileNotFoundError:
        return False

def run_queue(core_pid,core_birth,wait_for_queue=False):
    with (private/"campaign-queue.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX if wait_for_queue else fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (private/"core-finished").exists() and core_pid and same_process(core_pid,core_birth):
            time.sleep(10)
        for group in ("core","hardware","source","controls","ablations","cascade"):
            marker=private/(group+"-finished")
            if marker.exists():continue
            command=[sys.executable,"src/fleet.py" if group=="core" else "src/suite.py",group]
            print(json.dumps(dict(group=group,start=time.time())),flush=True)
            with (private/(group+"-queue.log")).open("a") as log:
                result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode or not marker.exists():
                raise RuntimeError(f"{group} coordinator stopped, exit={result.returncode}")
        (private/"all-finished").write_text(str(time.time()))
        print("finished finite queue",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--core-pid",type=int,default=0)
    parser.add_argument("--core-birth",default="")
    parser.add_argument("--wait-for-queue",action="store_true",help="wait for the preceding coordinator to release its lock")
    opts=parser.parse_args()
    run_queue(opts.core_pid,opts.core_birth,opts.wait_for_queue)
