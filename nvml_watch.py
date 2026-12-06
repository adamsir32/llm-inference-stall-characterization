"""Sample the same device without creating a CUDA context. Monotonic timestamps for correlation."""
import csv,sys,time
from pathlib import Path
import pynvml as nv
nv.nvmlInit();h=nv.nvmlDeviceGetHandleByIndex(0);target=Path(sys.argv[1])
with Path('results/nvml.csv').open('x',newline='') as f:
    w=csv.writer(f);w.writerow('mono_ns wall_ns sm_busy_pct mem_busy_pct clock_mhz watt hbm_used_B'.split())
    while not target.exists():
        u=nv.nvmlDeviceGetUtilizationRates(h)
        w.writerow([time.monotonic_ns(),time.time_ns(),u.gpu,u.memory,nv.nvmlDeviceGetClockInfo(h,nv.NVML_CLOCK_SM),nv.nvmlDeviceGetPowerUsage(h)/1000,nv.nvmlDeviceGetMemoryInfo(h).used]);f.flush();time.sleep(.1)
nv.nvmlShutdown()
