#!/usr/bin/env bash
# Same generation and AST tool, but the summary gets a fresh cache namespace on every wave.
set -u
for b in 0 1 2;do
 for policy in native budget;do
  n=summaryprivate_${policy}_$b;dir=phase2/raw/$n
  [[ ! -f $dir/done.json ]] || continue
  P2_PRIVATE_SUMMARY=1 OUT="$dir" python3 phase2/guarded.py "$n" "$VP" phase2/restore2.py "$policy" "$b" timing || echo "Failed $n"
 done
done
