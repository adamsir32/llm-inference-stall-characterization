#!/usr/bin/env bash
set -u
# The same already-built environments and weights are reused by each independent process.
for b in 0 1 2;do
 for pol in native early sync;do
    old=phase2/raw/restore_${pol}_chain_$b
    if [[ -f $old/done.json ]] && grep -q 'job_owner' "$old/waves.json";then continue;fi
    n=restore_${pol}_chain_${b}_mapped
    [[ -f phase2/raw/$n/done.json ]] || P2_TRACE_REV=_mapped OUT=phase2/raw/$n python3 phase2/guarded.py "$n" "$VP" phase2/restore2.py "$pol" "$b" chain || echo "Failed $n"
 done
done
n=restore_native_cupti_0_mapped
[[ -f phase2/raw/$n/done.json ]] || P2_TRACE_REV=_mapped OUT=phase2/raw/$n python3 phase2/guarded.py "$n" "$VP" phase2/restore2.py native 0 cupti || echo "Failed $n"
python3 phase2/schedule.py phase2/supplement.txt
for b in 0 1 2;do
 for kind in chain timing;do
  name=restore_budget_${kind}_$b
  [[ -f phase2/raw/$name/done.json ]] || OUT=phase2/raw/$name python3 phase2/guarded.py "$name" "$VP" phase2/restore2.py budget "$b" "$kind" || echo "Failed $name"
 done
done
for b in 0 1 2;do
 for spec in granite:normal granite:sync granite:cupti llama:normal;do
  fam=${spec%:*};kind=${spec#*:};name=sg_${fam}_${kind}_$b
  [[ ! -f phase2/raw/$name/done.json ]] || continue
  mkdir -p phase2/raw/$name
  if [[ $kind == cupti ]];then
   export STALL_SGL_WORKER_TRACE="$PWD/phase2/raw/$name" STALL_SGL_MODE="$kind" PYTHONPATH="$PWD/phase2/sgsite:$PWD/phase2:${PYTHONPATH:-}"
  fi
  OUT=phase2/raw/$name python3 phase2/guarded.py "$name" "$SP" phase2/sgdirect.py "$fam" "$kind" "$b" || echo "Failed $name"
  unset STALL_SGL_WORKER_TRACE STALL_SGL_MODE
 done
done
bash phase2/ncu.sh
python3 phase2/export_traces.py
