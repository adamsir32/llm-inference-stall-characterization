#!/usr/bin/env bash
set -u
for b in 0 1 2;do
  name=sg_granite_decode_$b
  dir=phase2/raw/$name
  [[ ! -f $dir/done.json ]] || continue
  mkdir -p "$dir"
  STALL_SGL_WORKER_TRACE="$PWD/$dir" STALL_SGL_MODE=decode PYTHONPATH="$PWD/phase2/sgsite:$PWD/phase2:${PYTHONPATH:-}" OUT="$dir" python3 phase2/guarded.py "$name" "$SP" phase2/sgdirect.py granite decode "$b" || echo "Failed $name"
done
