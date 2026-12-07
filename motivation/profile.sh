#!/usr/bin/env bash
set -eu
op=$1
m=$2
p="$OUT/$op"
"$NCU" --profile-from-start off --target-processes all --launch-count 1 --section LaunchStats --section Occupancy --section SpeedOfLight --section WarpStateStats --section SourceCounters --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active --export "$p" "$VP" motivation/d_chain.py --profile "$op" --tokens "$m"
"$NCU" --import "$p.ncu-rep" --page raw --csv > "$OUT/ncu.csv"
"$NCU" --import "$p.ncu-rep" --page source --print-source sass > "$OUT/sass.txt"
