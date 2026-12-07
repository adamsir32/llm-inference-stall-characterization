#!/usr/bin/env bash
set -u
for b in 1 2 3;do
  n=restore_native_cupti_$b;dir=phase2/raw/$n
  [[ ! -f $dir/done.json ]] || continue
  P2_COLLECTOR=local/collector13.so OUT="$dir" python3 phase2/guarded.py "$n" "$VP" phase2/restore2.py native "$b" cupti || echo "Failed $n"
done
