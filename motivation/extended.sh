#!/usr/bin/env bash
set -euo pipefail
base=${BASE:-$HOME/zzy/experiments/inference_stalls_v1}
vp=${VP:-$base/local/vlatest/bin/python}
sp=${SP:-$base/local/sglatest/bin/python}
export GDN_MODEL=${GDN_MODEL:-$PWD/local/gdn}
run(){
    local label=$1
    shift
    if [ ! -f "phase2/raw/$label/complete" ]; then
        bash motivation/runtime.sh "$label" "$@"
        touch "phase2/raw/$label/complete"
    fi
}
bash motivation/confirm.sh
for arm in restart aligned; do run "c_agent_$arm" "$vp" motivation/c_agent_engine.py "$arm"; done
for arm in restart unified int8; do run "c_sg_$arm" "$sp" motivation/c_sglang.py "$arm"; done
bash motivation/repeat_engines.sh
for chunk in 4096 2048; do run "c_num_$chunk" "$vp" motivation/c_numerics.py --chunk "$chunk"; done
for slots in 16 64; do run "c_sg_slots_$slots" "$sp" motivation/c_sglang.py unified --state-slots "$slots"; done
