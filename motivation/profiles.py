"""Read NCU raw CSV units and count actually issued MMA instructions at individual SASS PCs."""
import csv,gzip,re
from collections import defaultdict
from pathlib import Path
from analyze import RAW,write

METRICS=["dram__bytes_read.sum","dram__bytes_write.sum","lts__t_bytes.sum","gpu__time_duration.sum",
"launch__registers_per_thread","launch__shared_mem_per_block","launch__occupancy_limit_registers","launch__occupancy_limit_shared_mem",
"launch__occupancy_limit_warps","sm__warps_active.avg.pct_of_peak_sustained_active","sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
"smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio","smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
"smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio","smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio",
"smsp__average_warps_issue_stalled_wait_per_issue_active.ratio"]
def main():
    sums=[];isa=[]
    for p in sorted(RAW.glob("*/ncu.csv.gz")):
        with gzip.open(p,"rt",newline="") as f:header,units,*data=csv.reader(f)
        for row in data:
            for key in METRICS:
                if key not in header:continue
                i=header.index(key);number=row[i].replace(",","")
                if number in ("","n/a","N/A"):continue
                val=float(number);unit=units[i]
                mul={"Kbyte":1e3,"Mbyte":1e6,"Gbyte":1e9,"Kbyte/block":1e3,"nsecond":.001,"usecond":1,"msecond":1000,"ns":.001,"ms":1000}.get(unit,1)
                normalized={"Kbyte":"byte","Mbyte":"byte","Gbyte":"byte","Kbyte/block":"byte/block","nsecond":"us","usecond":"us","msecond":"us","ns":"us","ms":"us"}.get(unit,unit)
                sums.append(dict(run=p.parent.name,kernel=row[header.index("Kernel Name")],metric=key,value=val*mul,unit=normalized))
        s=p.parent/"sass.txt.gz"
        if not s.exists():continue
        lines=gzip.open(s,"rt").read().splitlines()
        i=next(i for i,x in enumerate(lines) if x.startswith("Address"))
        spans=[m.span() for m in re.finditer(r"-+",lines[i-1])]
        pcs=defaultdict(list)
        for l in lines[i:]:
            if not l.startswith("0x"):continue
            src=l[slice(*spans[1])]
            m=re.search(r"\b([HQ]GMMA\.[\w.]+|HMMA\.[\w.]+|MMA\.[\w.]+|MUFU\.[\w.]+|SHFL\.[\w.]+|FFMA|BAR\.SYNC[^ ]*)\b",src)
            if not m:continue
            cnt=l[slice(*spans[5])].strip().replace(",","")
            if cnt.isdigit() and int(cnt):pcs[m[1]].append(int(cnt))
        for op,counts in pcs.items():isa.append(dict(run=p.parent.name,opcode=op,nonzero_pcs=len(counts),instructions_executed=sum(counts)))
    write("ncu.csv",sums);write("sass.csv",isa)
if __name__=="__main__":main()
