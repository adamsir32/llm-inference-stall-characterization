"""Use the Phase 1 idle guard and recognize benchmark-owned worker process trees."""
import json,os,signal,subprocess,sys,time,uuid
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import guard

def ancestry(pid,root):
    visited=set()
    while pid>1 and pid not in visited:
        if pid==root:return True
        visited.add(pid)
        try:
            fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
            pid=int(fields[1])
        except (FileNotFoundError,ProcessLookupError,PermissionError):break
    return False

def others(root,marker,owned):
    for pid in guard.pids():
        proc=Path('/proc')/str(pid)
        try:
            identity=pid,(proc/'stat').read_text().rsplit(')',1)[1].split()[19]
            if identity in owned:continue
            if ancestry(pid,root) or os.getpgid(pid)==root:
                owned.add(identity);continue
            if ('AFFINITY_TRIAL_ID='+marker).encode() in (proc/'environ').read_bytes().split(b'\0'):
                owned.add(identity);continue
            return pid
        except (FileNotFoundError,ProcessLookupError):continue
        except PermissionError:return pid
    return None

def run(label,argv):
    attempts=Path('local/attempts');attempts.mkdir(exist_ok=True,parents=True)
    dest=Path(os.environ['OUT']).resolve()
    if dest.parent!=Path('phase2/raw').resolve() or dest.name!=label:raise ValueError('unexpected output directory for '+label)
    while True:
        while guard.pids():
            with (attempts/'availability.log').open('a') as f:f.write(guard.now()+' occupied\n')
            time.sleep(1800)
        entry=attempts/(label+'_'+str(time.time_ns()));entry.mkdir()
        marker=uuid.uuid4().hex;owned=set();foreign=None
        start=guard.now()
        dest.mkdir(exist_ok=True)
        with (entry/'log.txt').open('w') as log:
            job=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,AFFINITY_TRIAL_ID=marker,MEASURE_ATTEMPT_DIR=str(entry.resolve())))
            while job.poll() is None:
                foreign=others(job.pid,marker,owned)
                if foreign is not None:
                    if job.poll() is None:
                        try:os.killpg(job.pid,signal.SIGTERM)
                        except ProcessLookupError:pass
                    break
                try:job.wait(timeout=.65)
                except subprocess.TimeoutExpired:pass
            job.wait()
        (entry/'status.json').write_text(json.dumps(dict(start=start,end=guard.now(),code=job.returncode,foreign=foreign is not None,foreign_pid=foreign)))
        if foreign is not None:
            # Preserve the complete interrupted trial, including JSON and profiler files.
            if any(dest.iterdir()):dest.rename(dest.with_name(label+'_partial_'+str(time.time_ns())))
            continue
        if job.returncode:raise RuntimeError(f'{label} failed; see {entry}/log.txt')
        return
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
