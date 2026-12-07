#!/usr/bin/env bash
set -eu
"$NCU" --profile-from-start off --launch-count 1 --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,gpu__time_duration.sum --export "$OUT/copy" "$VP" motivation/c_device.py --profile-copy
"$NCU" --import "$OUT/copy.ncu-rep" --page raw --csv > "$OUT/ncu.csv"
