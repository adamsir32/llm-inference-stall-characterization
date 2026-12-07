#!/usr/bin/env bash
set -u
base=${BASE:-$HOME/zzy/experiments/inference_stalls_v1}
vp=${VP:-$base/local/vlatest/bin/python}
export GDN_MODEL=${GDN_MODEL:-$PWD/local/gdn}
for arm in restart unified int8; do
    if [ ! -f "phase2/raw/c_sg_$arm/complete" ]; then
        tag=c_sg_retry_$arm
        bash motivation/runtime.sh "$tag" "$base/local/sglatest/bin/python" motivation/c_sglang.py "$arm" && touch "phase2/raw/$tag/complete"
    fi
done
for block in 1 2; do
    if [ "$block" = 1 ]; then order="fp8_fusion_off fp8_fusion_on fp8_default bf16"; else order="fp8_default bf16 fp8_fusion_off fp8_fusion_on"; fi
    for arm in $order; do
        name=d_engine_repeat_${block}_$arm
        bash motivation/runtime.sh "$name" "$vp" motivation/d_engine.py "$arm" && touch "phase2/raw/$name/complete"
    done
done
