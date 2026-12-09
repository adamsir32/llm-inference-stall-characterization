"""Link real-agent restore submissions to request arrival and count observed connector copy entries."""
import pandas as pd
from trace_analysis import tables,save

def run():
    jobs=pd.read_csv(tables/"transfers.csv.gz")
    req=pd.read_csv(tables/"requests.csv.gz",low_memory=False)
    wave=["run","B","N","gap","wait"]
    key=wave+["rid"]
    cfg=["rep","mode","gpu","cpu","observer"]
    available=req[key+["arr"]].drop_duplicates()
    h=jobs[jobs.h2d.eq(1)&jobs.bytes.gt(0)].merge(available,on=key,validate="many_to_one")
    if h.empty:return
    observed=h.groupby(key+cfg,as_index=False).agg(arrival=("arr","first"),first_submit=("start","min"),
        last_poll=("polled","max"),polls=("polled","count"),job_count=("job","size"),load_bytes=("bytes","sum"),
        entries=("fragments","sum"),submit_thread_us=("submit_thread_us","sum"),
        submit_wall_us=("submit_wall_us","sum"),list_thread_us=("list_thread_us","sum"))
    observed.loc[observed.polls!=observed.job_count,"last_poll"]=float("nan")
    rows=[]
    def size_class(size):
        if size<=16*2**20:return "short"
        if size>=2**30:return "long"
        return "middle"
    for _,group in observed.groupby(wave):
        group=group.sort_values(["arrival","first_submit","rid"])
        longs=group[group.load_bytes>=2**30]
        preceding=None
        for r in group.to_dict("records"):
            arrival=r["arrival"];submit=r["first_submit"];kind=size_class(r["load_bytes"])
            other=longs[longs.rid!=r["rid"]]
            r.update(size_class=kind,previous_class=preceding,
                earlier_long_requests=int((other.arrival<arrival).sum()),
                ongoing_long_at_arrival=int(((other.first_submit<=arrival)&(arrival<other.last_poll)).sum()),
                ongoing_long_at_submit=int(((other.first_submit<=submit)&(submit<other.last_poll)).sum()))
            preceding=kind;rows.append(r)
    save("restore_order.csv.gz",rows)
    controls=pd.DataFrame(rows)
    controls=controls[(controls["mode"]=="native") & controls.observer.eq(1) & controls.gpu.eq(48)
                      & controls.cpu.eq(24) & controls.B.eq(64) & controls.N.eq(16384) & controls.job_count.eq(1)]
    if len(controls):
        stages=controls.groupby(["run","rep","size_class"],as_index=False).agg(
            jobs=("rid","size"),bytes_p50=("load_bytes","median"),entries_p50=("entries","median"),
            list_cpu_p50_us=("list_thread_us","median"),submit_cpu_p50_us=("submit_thread_us","median"),
            submit_cpu_p95_us=("submit_thread_us",lambda x:x.quantile(.95)),submit_wall_p50_us=("submit_wall_us","median"))
        save("native_restore_cpu.csv",stages.to_dict("records"))
    fragments=pd.read_csv(tables/"fragments.csv.gz")
    owners=h[["run","job","B","N","gap","wait"]].drop_duplicates()
    linked=fragments[fragments.h2d.eq(1)].merge(owners,on=["run","job"],validate="many_to_one")
    sizes=linked.groupby(wave+cfg+["bytes_per_entry"],as_index=False).agg(entries=("entries","sum"),jobs=("job","nunique"))
    sizes["bytes"]=sizes.entries*sizes.bytes_per_entry
    if sizes.bytes.sum()!=h.bytes.sum():raise ValueError("request-owned copy entry bytes do not match job bytes")
    save("restore_fragments.csv",sizes.to_dict("records"))

if __name__=="__main__":run()
