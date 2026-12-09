"""Associate reported GPU axis order, host copy representation, submitted fragments and KV content checks."""
from collections import Counter
from trace_analysis import root,raw,get,jsonl,save


def run():
    path=root/"raw/layout-selection.json"
    if not path.exists():return
    rows=[]
    for setup in get(path):
        folder=raw/("v2-"+setup["attempt"])
        if not (folder/".verified").exists():continue
        cfg=get(folder/"config.json")
        layouts=[get(p) for p in folder.glob("layout-*.json")]
        if len(layouts)>1:raise ValueError("multiple registered layouts in a single-rank run")
        row=dict(**setup,run=folder.name,gpu=cfg["gpu"],cpu=cfg["cpu"],completed=(folder/"done.json").exists(),
                 queried_layout=cfg.get("process_options",{}).get("VLLM_KV_CACHE_LAYOUT"),
                 canonical_requested=cfg["mode"]=="canonical")
        if layouts:
            geometry=layouts[0]
            region_bytes=[t["page_bytes"] for t in geometry["tensors"]]
            row.update(regions=len(region_bytes),region_min_bytes=min(region_bytes),region_max_bytes=max(region_bytes),
                       group_refs=sum(map(len,geometry["group_refs"])),
                       host_fill=geometry["handlers"].get("load",{}).get("fill"))
        if cfg["observe"] and cfg["mode"] in ("blockverify","blockmajor","canonical","mpdirect","readnative"):
            checks=[];entries=Counter()
            methods=Counter()
            for f in folder.glob("engine-*.jsonl"):
                for e in jsonl(f):
                    if e["kind"]=="verify":checks.append(e)
                    if e["kind"]=="list":methods[e["layout_method"]]+=1
                    if e["kind"]=="submit" and e["h2d"]:
                        for n,count in e["sizes"].items():entries[int(n)]+=count
            row.update(observed_fill=",".join(sorted(methods)),checked_jobs=len(checks),sample_bytes=sum(e["bytes"] for e in checks),
                       digest_matches=sum(e["host"]==e["device"] for e in checks),
                       submitted_entries=sum(entries.values()),smallest_entry=min(entries,default=None),largest_entry=max(entries,default=None))
        rows.append(row)
    save("layout_runtime.csv",rows)


if __name__=="__main__":run()
