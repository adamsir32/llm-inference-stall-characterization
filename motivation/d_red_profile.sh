#!/usr/bin/env bash
set -eu
"$NCU" --profile-from-start off --launch-count 1 --section LaunchStats --section Occupancy --section WarpStateStats --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,gpu__time_duration.sum --export "$OUT/kernel" "$VP" motivation/d_reduction.py --profile "$1"
"$NCU" --import "$OUT/kernel.ncu-rep" --page raw --csv > "$OUT/ncu.csv"
