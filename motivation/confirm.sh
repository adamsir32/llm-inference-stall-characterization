#!/usr/bin/env bash
set -eu
p=${VP:-$HOME/zzy/experiments/inference_stalls_v1/local/vlatest/bin/python}
run() {
    local label=$1
    shift
    bash motivation/runtime.sh "$label" "$@"
    touch "phase2/raw/$label/complete"
}
run d_reduction "$p" motivation/d_reduction.py
for arm in discover known; do run "d_red_$arm" bash motivation/d_red_profile.sh "$arm"; done
for block in 1 2; do
    run "d_chain_repeat_$block" "$p" motivation/d_chain.py
    run "d_residency_repeat_$block" "$p" motivation/d_residency.py
done
