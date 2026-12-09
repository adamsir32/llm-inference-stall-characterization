"""Count completed planned conditions and accepted waves without acquiring the GPU."""
import json
from pathlib import Path
import time
from fleet import cases as core_cases
from suite import cases as suite_cases

def coverage(root):
    raw=root/"raw"; private=root/"private"
    seen=set();done_series=set();fail_series=set()
    for series in raw.iterdir():
        if not series.is_dir():continue
        for attempt in series.iterdir():
            if not attempt.is_dir():continue
            if (attempt/"done.json").exists():done_series.add(series.name)
            if (attempt/"failure.json").exists():fail_series.add(series.name)
            config=attempt/"config.json"
            if not (config.exists() and series.name.startswith("v2-")):continue
            cfg=json.loads(config.read_text())
            for b,n,g,w in cfg["waves"]:
                wave=attempt/f"wave-{b}-{n}-{g}-{w}"
                if (wave/"before.json").exists() and (wave/"after.json").exists():
                    seen.add((cfg["rep"],cfg["mode"],cfg["gpu"],cfg["cpu"],int(cfg["observe"]),b,n,g,w))
    groups={}
    for name in ("core","hardware","source","controls","ablations","cascade"):
        demand=set();standalone=set()
        if name=="core":services=core_cases(name)
        else:
            services=[]
            for fn,args in suite_cases(name):
                if fn.__name__=="standalone":
                    standalone.add(args[0]);continue
                rep,mode,gpu,cpu,waves,observer=args[:6]
                services.append((rep,mode,gpu,cpu,observer,waves))
        for rep,mode,gpu,cpu,observe,waves in services:
            for wave in waves:demand.add((rep,mode,gpu,cpu,int(observe),*wave))
        missing=demand-seen
        groups[name]=dict(waves_planned=len(demand),waves_accepted=len(demand & seen),
                          standalone_planned=len(standalone),standalone_accepted=len(standalone & done_series),
                          planned_waves=sorted(demand),planned_standalone=sorted(standalone),
                          missing_waves=sorted(missing),missing_standalone=sorted(standalone-done_series),
                          iteration_finished=(private/(name+"-finished")).exists())
    finished=(private/"all-finished").exists() and all(g["iteration_finished"] for g in groups.values())
    accepted=all(not g["missing_waves"] and not g["missing_standalone"] for g in groups.values())
    return dict(final=finished and accepted,snapshot_unix=time.time(),groups=groups,
                failed_series_without_completed_attempt=sorted(fail_series-done_series),
                coordinator_finished=finished)
if __name__=="__main__":print(json.dumps(coverage(Path.cwd()),indent=2))
