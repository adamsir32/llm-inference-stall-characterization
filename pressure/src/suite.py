"""Finite sequential experiment list with distinct warmups, telemetry and failure preservation."""
import json
import os
from pathlib import Path
import random
import re
import subprocess as sp
import sys
import time
import traceback
from services import c,run,root,src

def snapshot_between_cases():
    request=root/"private/snapshot-request"
    if not request.exists():return
    name=request.read_text().strip()
    if not re.fullmatch(r"snapshot-[a-z0-9-]+",name):raise ValueError("unexpected snapshot name")
    request.rename(request.with_name(name+"-requested"))
    with (root/"private"/(name+".log")).open("w") as log:
        known=root/"private/downloaded-sha256"
        opts=["--known="+known.name] if known.exists() else []
        sp.run([sys.executable,str(src/"snapshot.py"),name,*opts],stdout=log,stderr=log,check=False)

def standalone(label,cmd,extra=None,companion=False):
    series=root/"raw"/label;series.mkdir(exist_ok=True)
    if list(series.glob("*/done.json")):return
    c.free_gpu();out=series/str(time.time_ns());out.mkdir()
    cmd=[str(z).replace("@OUT@",str(out)) for z in cmd];env={**c.env,**(extra or {})}
    from provenance import record
    record(out,cmd)
    (out/"command.json").write_text(json.dumps([s.replace(str(root),".") for s in cmd]))
    with (out/"data.csv").open("w") as f,(out/"stderr.log").open("w") as log:
        proc=sp.Popen(cmd,env=env,stdout=f,stderr=log,start_new_session=True)
        host=None
        try:
            if companion:
                host=c.spawn([sys.executable,src/"tools_host.py",out/"tools.json",3,12],out/"host.log")
            while proc.poll() is None:
                if c.foreign((proc.pid,)):raise InterruptedError("foreign GPU process")
                time.sleep(1)
            if proc.returncode:raise RuntimeError("exit "+str(proc.returncode))
            if label in ("arbitration-nsys","arbitration-nsys-methods"):
                sp.run([sys.executable,str(src/"nsys_extract.py"),str(out)],stdout=log,stderr=log,check=True)
            if host and host.wait(45):raise RuntimeError("CPU companion exit")
            (out/"done.json").write_text(json.dumps(dict(finished=time.time())))
        except BaseException as e:
            (out/"failure.json").write_text(json.dumps(dict(error=repr(e))));raise
        finally:
            c.stop(proc)
            if host:c.stop(host)

def disconnected_replays():
    """Replay only unfinished waves from a confirmed relay failure, once per source attempt."""
    from relay_failures import confirmed_disconnects
    raw=root/"raw"
    repaired=set()
    for config in raw.glob("v2-*/*/config.json"):
        options=json.loads(config.read_text()).get("process_options",{})
        if options.get("replay_from"):repaired.add(str(options["replay_from"]))
    for failure in sorted(raw.glob("v2-*/*/failure.json")):
        trial=failure.parent
        if trial.name in repaired or any(trial.parent.glob("*/done.json")):continue
        if not confirmed_disconnects(trial):continue
        cfg=json.loads((trial/"config.json").read_text())
        if cfg.get("process_options",{}).get("replay_from"):continue
        missing=[]
        for wave in cfg["waves"]:
            dest=trial/("wave-"+"-".join(map(str,wave)))
            if (dest/"after.json").exists():continue
            missing.append(tuple(wave))
        yield run,(cfg["rep"],cfg["mode"],cfg["gpu"],cfg["cpu"],missing,cfg["observe"],str(trial.relative_to(raw)))

def reference_history_replays():
    """Restore the original wave order and relay configuration needed for same-seed policy comparisons."""
    from relay_failures import confirmed_disconnects
    seen=set()
    for marker in sorted((root/"raw").glob("v2-*/*/failure.json")):
        trial=marker.parent
        series=trial.parent
        if series in seen or any(series.glob("*/done.json")):continue
        cfg=json.loads((trial/"config.json").read_text())
        if cfg["mode"] not in ("service48","gpumatched") or cfg.get("process_options",{}).get("replay_from"):continue
        waves=[tuple(wave) for wave in cfg["waves"]]
        if waves!=[(32,32768,0,0),(64,16384,0,0),(64,-1,0,0)] or not confirmed_disconnects(trial):continue
        seen.add(series)
        yield run,(cfg["rep"],cfg["mode"],cfg["gpu"],cfg["cpu"],waves,cfg["observe"])

def cases(group):
    modern=c.modern
    profile=root/"private/bin/arb"
    stress=[(32,16384,0,100),(64,8192,12,0)]
    join=(8,-3,0,0)
    if group=="cascade":
        # Rep 3 located a delay before the short job's first backend call. Replicate
        # this observed path on two existing normal-run seeds with reversed pair order.
        for seed,modes in ((0,("pr70741default","pr70741mid")),(1,("pr70741mid","pr70741default"))):
            for mode in modes:
                yield run,(seed,mode,24,12,[join],1)
        for rep in range(3):
            output_modes=["native","readynative","readypriority"]
            random.Random(347+rep).shuffle(output_modes)
            for mode in output_modes:
                yield run,(rep,mode,24,12,[(8,-2,0,0)],1)
            for observe in ((0,1) if rep%2==0 else (1,0)):
                yield run,(rep,"fixedbatch",24,12,[join],observe)
                modes=["cascadebase","cascadecap","cascadeblock","cascadeblockcap","taillocal"]
                random.Random(719+2*rep+observe).shuffle(modes)
                for mode in modes:
                    yield run,(rep,mode,48,24,[(64,16384,0,0)],observe)
                yield run,(5+2*rep+observe,"counterfact",24,12,[join],0)
        yield run,(11,"counterfact",24,12,[join],0)
        return
    for rep in range(3 if group=="hardware" else 4):
        if group=="hardware":
            yield standalone,(f"arbitration-r{rep}",[profile,rep])
            yield standalone,(f"tail-r{rep}",[profile,rep,"tail"])
            yield standalone,(f"layers-r{rep}",[modern,src/"layers.py",rep,"@OUT@/layers.jsonl"])
            if rep==0:
                # Run the unextended real-tool workload early. Its later entry reuses the completed run.
                yield run,(rep,"native",48,24,[(32,-1,0,0),(64,-1,0,0),(128,-1,6,0),(128,0,0,0)],0)
            yield standalone,(f"host-alone-r{rep}",[sys.executable,src/"tools_host.py","@OUT@/tools.json",3,8])
            yield standalone,(f"host-control-r{rep}",[profile,rep,"host"])
            yield standalone,(f"host-dma-r{rep}",[profile,rep,"host"],None,True)
            yield run,(rep,"native",24,12,[(8,-2,0,0)],0)
            yield run,(rep,"priority",24,12,[(8,-2,0,0)],0)
            for observe in ((0,1) if rep%2==0 else (1,0)):
                yield run,(rep,"native",24,12,[(16,8192,0,0)],observe)
            if rep==0:
                yield run,(rep,"native",24,12,[(8,-2,0,0)],1)
                yield standalone,("arbitration-nsys",["/usr/local/cuda/bin/nsys","profile","--sample=none","--cpuctxsw=none","--trace=cuda,nvtx","-o","@OUT@/arb",profile,rep,"profile"])
        if group=="source":
            if rep==0:
                yield standalone,("arbitration-direct-cupti",[sys.executable,src/"profile_methods.py","direct",rep,"@OUT@"])
                yield standalone,("arbitration-nsys-methods",[sys.executable,src/"profile_methods.py","nsys",rep,"@OUT@"])
                # Cover admission, allocator pressure and patch compatibility early. These are
                # the identical planned seeds/configurations from controls and ablations.
                yield run,(3,"native",12,4,stress+[join],1)
                yield run,(3,"bytecapnew",12,4,[stress[0],join],1)
                for mechanism in ("native","counterfact","pr69923","pr65519","pr70741","pr66511"):
                    yield run,(rep,mechanism,24,12,[join],0)
            if rep==0:yield run,(rep,"native",48,24,[(16,65536,0,0)],1)
            if rep==3:yield run,(rep,"native",48,24,[(32,32768,0,0),(64,16384,0,0)],1)
            yield run,(rep,"native",48,24,[(32,-1,0,0),(64,-1,0,0),(128,-1,6,0),(128,0,0,0)],int(rep==3))
            yield run,(rep,"native",48,24,[(64,-4,0,0),(128,-4,6,0)],int(rep==3))
            yield run,(rep,"gpu",48,0,[(64,-4,0,0)],int(rep==3))
            yield run,(rep,"gpu",48,0,[(64,-1,0,0)],int(rep==3))
            if rep<3:yield run,(rep,"relay100",48,24,[(128,0,0,0)],0)
            yield run,(rep,"gpu",48,0,[(32,32768,0,0),(64,16384,0,0)],0)
            yield run,(rep,"native",48,4,[(64,16384,0,0)],0)
            yield run,(rep,"hot2",48,24,[(32,32768,0,0),(64,16384,0,0),(64,-1,0,0)],int(rep==3))
            yield run,(rep,"hot3",48,24,[(64,16384,0,0)],int(rep==3))
            yield run,(rep,"auto",56,24,[(32,32768,0,0),(64,16384,0,0),(64,-1,0,0)],int(rep==3))
            yield run,(rep,"hotcap",48,24,[(64,16384,0,0)],int(rep==3))
        if group=="controls":
            if rep==0:
                # Retry the two waves lost to upstream disconnects in the third automatic-pool run.
                # Each wave clears both caches. Keeping the source wave also preserves max_model_len.
                failed=root/"raw/v2-auto-g56-c24-r2-o0-32x32768g0w0.64x16384g0w0.64x-1g0w0"
                if any(failed.glob("*/failure.json")) and not any(failed.glob("*/done.json")):
                    yield run,(2,"auto",56,24,[(64,16384,0,0),(64,-1,0,0)],0,failed.name)
                failed=root/"raw/v2-native-g48-c24-r3-o1-32x32768g0w0.64x16384g0w0"
                if any(failed.glob("*/failure.json")) and not any(failed.glob("*/done.json")):
                    yield run,(3,"native",48,24,[(64,16384,0,0)],1,failed.name)
                yield run,(0,"early",24,12,[join],0)
            if rep<3:
                yield run,(rep,"hostprofile",24,12,[(8,-2,0,0)],1)
                yield run,(rep,"burstprofile",48,24,[(64,16384,0,0)],1)
            # Rotate the original workflow, extended read timeout and soft GPU retention.
            arms=("readnative","read420","ttlhigh")
            k=rep%len(arms)
            for mode in arms[k:]+arms[:k]:
                yield run,(rep,mode,48,24,[(64,16384,0,0)],int(rep==3))
            yield run,(rep,"native",48,24,[(64,-4,0,0),(128,-4,6,0)],int(rep==3))
            yield run,(rep,"gpu",48,0,[(64,-4,0,0)],int(rep==3))
            settings=[("native",12,4,stress+[join]),("native",24,24,stress),("gpu",12,0,stress+[join]),
                      ("limit2",12,4,[stress[0],join]),("bytecap",12,4,[stress[0],join]),("bytecapnew",12,4,[stress[0],join]),("ttl",12,4,[stress[0]]),
                      ("budget",12,4,[stress[0],join]),("canonical",12,4,[stress[0],join])]
            random.Random(49+rep).shuffle(settings)
            for mode,g,cpu,waves in settings:yield run,(rep,mode,g,cpu,waves,int(rep==3))
        if group=="ablations":
            if rep==0:
                # The instrumented TTL replay uses a shorter relay keep-alive. Match it in the reference.
                ttl=root/"raw/v2-ttlhigh-g48-c24-r3-o1-64x16384g0w0"
                pending=any(a[1]=="ttlhigh" and a[0]==3 for _,a in disconnected_replays())
                replayed=any(json.loads(p.read_text()).get("process_options",{}).get("replay_from") for p in ttl.glob("*/config.json"))
                if pending or replayed:yield run,(3,"readnativerepair",48,24,[(64,16384,0,0)],1)
            if rep==0:
                for control_rep in range(3):
                    yield standalone,(f"backend-r{control_rep}",[modern,src/"backend_dependency.py",control_rep,"@OUT@/backend.jsonl"])
            if rep==0:yield run,(rep,"blockverify",24,12,[join],1)
            yield run,(rep,"blockmajor",24,12,[join],int(rep==3))
            yield run,(rep,"blockmajor",48,24,[(64,16384,0,0)],int(rep==3))
            yield run,(rep,"mpdirect",12,4,[stress[0],join],int(rep==3))
            yield run,(rep,"service48",48,24,[(32,32768,0,0),(64,16384,0,0),(64,-1,0,0)],int(rep==3))
            yield run,(rep,"gpumatched",48,0,[(32,32768,0,0),(64,16384,0,0),(64,-1,0,0)],int(rep==3))
            yield run,(rep,"gpumatched",48,0,[(64,-4,0,0),(128,-4,6,0)],int(rep==3))
            yield run,(rep,"hot2solo",48,24,[(64,16384,0,0)],int(rep==3))
            if rep==2:
                yield run,(rep,"service48repair",48,24,[(64,16384,0,0),(64,-1,0,0)],0)
                yield run,(4,"counterfact",24,12,[join],0)
            for mode in ("native","counterfact","early","splitready","pr69923","pr65519","pr70741","pr66511","pr65519default","pr70741default","pr70741mid","budget64","budget1024","adaptive"):
                yield run,(rep,mode,24,12,[join],int(rep==3))
if __name__=="__main__":
    from itertools import chain
    from provenance import begin_controller
    begin_controller()
    group=sys.argv[1]
    if group=="hardware" and not (root/"raw/model-hashes.json").exists():
        sp.run([sys.executable,str(src/"model_hashes.py")],env=c.env,check=True)
    planned=cases(group)
    if group=="cascade":
        planned=chain(reference_history_replays(),planned)
    if group in ("ablations","cascade"):
        planned=chain(disconnected_replays(),planned,disconnected_replays())
    for fn,args in planned:
        snapshot_between_cases()
        while True:
            try:fn(*args);break
            except InterruptedError:
                time.sleep(1800)
            except Exception:
                with open("raw/failures.jsonl","a") as f:f.write(json.dumps({"case":str(args),"trace":traceback.format_exc()})+"\n")
                break
    snapshot_between_cases()
    (root/"private"/(group+"-finished")).write_text(str(time.time()))
