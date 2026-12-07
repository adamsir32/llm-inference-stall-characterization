#!/usr/bin/env bash
# Serial campaigns, each on an otherwise idle GPU. Independent failures retain their logs.
set -u
one(){ local label=$1;shift; [[ -f phase2/raw/$label/done.json ]] || OUT=phase2/raw/$label python3 phase2/guarded.py "$label" "$@" || echo "Failed $label"; }
for policy in native early sync;do one restore_${policy}_chain_0 "$VP" phase2/restore2.py "$policy" 0 chain;done
one restore_native_cupti_0 "$VP" phase2/restore2.py native 0 cupti
for b in 0 1 2;do
 for pol in native early sync;do
  one restore_${pol}_timing_$b "$VP" phase2/restore2.py "$pol" "$b" timing
  if [[ $b != 0 ]]; then one restore_${pol}_chain_$b "$VP" phase2/restore2.py "$pol" "$b" chain;fi
 done
 for fam in granite llama;do
  for fw in vllm sglang;do one http_${fw}_${fam}_$b "$VP" phase2/http2.py "$fw" "$fam" "$b";done
 done
done
