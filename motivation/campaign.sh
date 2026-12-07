#!/usr/bin/env bash
# Usage from an isolated run root. One GPU job at a time, with the idle guard on each process.
set -u
BASE=${BASE:-$HOME/zzy/experiments/inference_stalls_v1}
VP=${VP:-$BASE/local/vlatest/bin/python}
export GDN_MODEL=${GDN_MODEL:-$PWD/local/gdn}
mkdir -p motivation/logs
status=motivation/logs/campaign.tsv
run() {
    local label=$1
    shift
    if [ -e "phase2/raw/$label/complete" ]; then return; fi
    echo "$(date -Is) start $label" >> "$status"
    if bash motivation/runtime.sh "$label" "$@" >> "motivation/logs/$label.log" 2>&1; then
        touch "phase2/raw/$label/complete"
        echo "$(date -Is) ok $label" >> "$status"
    else
        echo "$(date -Is) ERROR $label" >> "$status"
    fi
}
run d_chain "$VP" motivation/d_chain.py
run d_attention "$VP" motivation/d_attention.py
run d_residency "$VP" motivation/d_residency.py
run c_device "$VP" motivation/c_device.py
for op in bf16 fp8 norm swiglu; do
    for t in 512 1; do run "d_ncu_${op}_${t}" bash motivation/profile.sh "$op" "$t"; done
done
for op in bf16 fp8; do run "d_nsys_$op" bash motivation/systems.sh "$op" 512; done
for mode in hot cold; do run "d_res_${mode}" bash motivation/d_res_profile.sh "$mode" 1; done
run c_counters bash motivation/c_profile.sh
for arm in bf16 fp8_default fp8_fusion_on fp8_fusion_off; do run "d_engine_$arm" "$VP" motivation/d_engine.py "$arm"; done
if [ -f "$GDN_MODEL/verified" ]; then
    for arm in restart aligned replayssm; do run "c_engine_$arm" "$VP" motivation/c_engine.py "$arm"; done
fi
echo "$(date -Is) finished" >> "$status"
