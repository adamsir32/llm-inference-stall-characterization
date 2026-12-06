#!/usr/bin/env bash
# Run from a fresh exported working directory. Preserve the published measurements.
set -euo pipefail
: "${LLAMA:?model directory}" "${GRANITE:?model directory}" "${PY:?absolute legacy Python}"
if [[ -d results && -n "$(find results -maxdepth 1 -type d ! -name results ! -name software -print -quit)" ]]; then
 echo 'Use a fresh run directory as described in REPRODUCE.md.' >&2; exit 2
fi
mkdir -p local/ncu_tmp results/ncu
export HF_HUB_OFFLINE=1
: "${CUDA_HOME:=$PWD/local/toolkit/usr/local/cuda-13.0}"; export CUDA_HOME CUDA_PATH="$CUDA_HOME"
legacy_ld=${LD_LIBRARY_PATH:-}
modern_ld="$PWD/local/compat/usr/local/cuda-13.0/compat:$CUDA_HOME/targets/x86_64-linux/lib:$legacy_ld"
vpython="$PWD/local/vlatest/bin/python"; spython="$PWD/local/sglatest/bin/python"
for p in "$PY" "$vpython" "$spython"; do test -x "$p"; done
python3 -c 'import sys; assert sys.version_info >= (3,11)'
guard(){ python3 guard.py "$@"; }
export VLLM_ENABLE_V1_MULTIPROCESSING=0
bash campaign.sh
for f in llama granite; do
 id=${f}_graph_0_trace
 "$PY" pack_trace.py "local/$id.sqlite" "local/${id}_public.sqlite" >>results/nsys_manifest.txt
 cp "local/${id}_public.sqlite.gz" "results/$id/activity.sqlite.gz"
done
for b in 0 1 2; do
 guard "dma_$b" "$PY" dma_probe.py "$b"
 OUT="results/restore_$b" MODEL="$LLAMA" FENCE_STORE=1 guard "restore_$b" "$PY" restore.py
 case "$b" in 0) qs=(256 1024 4096);;1) qs=(1024 4096 256);;2) qs=(4096 256 1024);;esac
 for q in "${qs[@]}";do guard "collision_${b}_$q" "$PY" collision.py "$b" "$q";done
 for pool in 256 1024; do guard "pool_${pool}_$b" "$PY" kv_pressure.py "$pool" "$b";done
 for mp in 0 1; do for m in native ngram;do STALL_MP=$mp guard "spec_${mp}_${m}_$b" "$PY" spec_probe.py "$m" "$b";done;done
done
m=gpu__time_duration.sum,sm__cycles_active.avg.pct_of_peak_sustained_elapsed,sm__cycles_active.min,sm__cycles_active.max,sm__warps_active.avg.pct_of_peak_sustained_active,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,launch__waves_per_multiprocessor,launch__registers_per_thread,launch__shared_mem_per_block_allocated,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__warp_issue_stalled_not_selected_per_warp_active.pct
for v in llama:gemm:nvjet_tst_64x8 llama:kv:reshape_and_cache_flash granite:moe:fused_moe;do
 IFS=: read -r f k regex <<<"$v"; model=$LLAMA; [[ $f != granite ]] || model=$GRANITE
 MODEL="$model" TMPDIR="$PWD/local/ncu_tmp" guard "ncu_$k" /usr/local/cuda/bin/ncu --profile-from-start off --graph-profiling node --kernel-name "regex:$regex" --launch-count 1 --cache-control none --clock-control none --page raw --csv --print-units base --metrics "$m" --log-file "$PWD/results/ncu/$k.csv" "$PY" kernel_profile.py || echo "$k NCU failed; retain its log" >&2
done
PROFILE_EAGER=1 MODEL="$LLAMA" TMPDIR="$PWD/local/ncu_tmp" guard ncu_eager /usr/local/cuda/bin/ncu --profile-from-start off --kernel-name 'regex:(nvjet|gemm|gemv)' --launch-count 1 --cache-control none --clock-control none --page raw --csv --print-units base --metrics gpu__time_duration.sum,sm__cycles_active.avg.pct_of_peak_sustained_elapsed,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct --log-file "$PWD/results/ncu/eager.csv" "$PY" kernel_profile.py
export LD_LIBRARY_PATH="$modern_ld" PATH="$PWD/local/sglatest/bin:$CUDA_HOME/bin:$PATH" SGLANG_ENABLE_JIT_DEEPGEMM=0
for b in 0 1 2; do
 guard modern_dma_$b "$vpython" modern_dma.py "$b"
 DMA_4G=1 guard dma4_$b "$vpython" modern_dma.py "$b"
 guard native_ready_$b "$vpython" native_restore.py "$b"
 policies=(check sync); [[ "$b" != 1 ]] || policies=(sync check)
 for p in "${policies[@]}";do RESTORE_POLICY=$p guard "native_${p}_$b" "$vpython" native_restore.py "$b";done
 guard http_restore_$b "$PY" http_restore.py "$b"
 RESTORE_POLICY=sync guard sync_http_restore_$b "$PY" http_restore.py "$b"
done
DMA_4G=1 DMA_PROFILE=1 guard dma4_profile_0 "$vpython" modern_dma.py 0
"$PY" dma_trace.py
export VLLM_ENABLE_V1_MULTIPROCESSING=1
for fw in latest sglatest;do
 inter=$vpython; [[ $fw != sglatest ]] || inter=$spython
 for fam in llama granite;do
  model=$LLAMA; [[ $fam != granite ]] || model=$GRANITE
  for study in standard cold profile;do
   if [[ "$fam" == granite && "$study" == cold ]];then continue;fi
   blocks=(0 1 2); [[ $study != profile ]] || blocks=(0)
   for b in "${blocks[@]}";do id=${fw}_${fam}_${study}_$b
    guard "$id" "$PY" http_suite.py --framework "$fw" --python "$inter" --family "$fam" --model "$model" --study "$study" --block "$b" --out "results/$id"
   done
  done
 done
done
"$PY" export_kineto.py
"$PY" software_inventory.py legacy; "$vpython" software_inventory.py vllm; "$spython" software_inventory.py sglang
"$PY" environment.py
