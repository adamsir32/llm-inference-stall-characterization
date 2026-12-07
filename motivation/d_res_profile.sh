#!/usr/bin/env bash
set -eu
"$NCU" --profile-from-start off --cache-control none --replay-mode application --launch-count 1 --metrics dram__bytes_read.sum,lts__t_bytes.sum,gpu__time_duration.sum --export "$OUT/residency" "$VP" motivation/d_residency.py --profile --mode "$1" --tokens "$2"
"$NCU" --import "$OUT/residency.ncu-rep" --page raw --csv > "$OUT/ncu.csv"
