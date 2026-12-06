"""Run one experiment on an idle GPU, retaining logs from every attempt."""
from pathlib import Path
import datetime,json,os,shutil,signal,subprocess,sys,time,uuid
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def pids():return {int(x) for x in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).split() if x.isdecimal()}
def others(group,marker,owned):
    for p in pids():
        try:
            # Retain identity across profiler teardown, when /proc/PID/environ may
            # cease to be readable. PID and process birth time jointly identify it.
            fields=Path(f'/proc/{p}/stat').read_text().rsplit(')',1)[1].split()
            identity=(p,fields[19])
            if identity in owned:continue
            if os.getpgid(p)==group:
                owned.add(identity);continue
            # Nsight Systems may create a separate process group for its target.
            if ('AFFINITY_TRIAL_ID='+marker).encode() in Path(f'/proc/{p}/environ').read_bytes().split(b'\0'):
                owned.add(identity);continue
            return p
        except (FileNotFoundError,ProcessLookupError):pass
        except PermissionError:return p
    return None
def run(label,argv):
    root=Path('local')/'attempts';root.mkdir(exist_ok=True,parents=True)
    while True:
        while pids():
            with (root/'availability.log').open('a') as f:f.write(now()+' occupied\n')
            time.sleep(1800)
        log=root/(label+'_'+str(time.time_ns()));log.mkdir()
        # Append-only CSVs from an interrupted trial must not enter the next trial.
        dest=Path(os.environ.get('OUT','results'))
        def measurements():
            return [*dest.glob('*.csv'), *dest.glob('*.csv.gz')]
        sizes={p:p.stat().st_size for p in measurements()}
        with (log/'log.txt').open('w') as f:
            marker=uuid.uuid4().hex
            proc=subprocess.Popen(argv,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,AFFINITY_TRIAL_ID=marker,MEASURE_ATTEMPT_DIR=str(log.resolve())))
            start=now();foreign=False;foreign_pid=None;owned=set()
            while proc.poll() is None:
                foreign_pid=others(proc.pid,marker,owned)
                if foreign_pid is not None:
                    foreign=True
                    if proc.poll() is None:
                        try:os.killpg(proc.pid,signal.SIGTERM)
                        except ProcessLookupError:pass
                    break
                try:proc.wait(timeout=.65)
                except subprocess.TimeoutExpired:pass
            proc.wait()
        (log/'status.json').write_text(json.dumps(dict(start=start,end=now(),code=proc.returncode,foreign=foreign,foreign_pid=foreign_pid)))
        if foreign:
            for path in measurements():
                size=sizes.get(path,0)
                if path.exists() and path.stat().st_size>size:
                    with path.open('rb+') as data,(log/(path.name+'.rejected')).open('wb') as backup:
                        data.seek(size);shutil.copyfileobj(data,backup);data.truncate(size)
                    if size==0:path.unlink()
            time.sleep(1800);continue
        if proc.returncode:raise RuntimeError(f'{label}: {log}/log.txt')
        return log
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
