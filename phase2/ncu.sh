#!/usr/bin/env bash
set -u
mkdir -p local/ncu_tmp
export TMPDIR="$PWD/local/ncu_tmp"
metrics=gpu__time_duration.sum,sm__cycles_active.avg.pct_of_peak_sustained_elapsed,sm__cycles_active.min,sm__cycles_active.max,sm__warps_active.avg.pct_of_peak_sustained_active,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_op_read.sum,lts__t_sector_hit_rate.pct,l1tex__t_sector_hit_rate.pct,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,launch__waves_per_multiprocessor,launch__registers_per_thread,launch__shared_mem_per_block_allocated,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct
for fam in granite llama;do
 model=$LLAMA; [[ $fam != granite ]] || model=$GRANITE
 for b in 1 8 32;do
  name=ncu_${fam}_$b;dir=phase2/raw/$name;mkdir -p "$dir"
  # A single representative layer for each distinct kernel name. Separate from normal and Systems.
  OUT="$dir" python3 guard.py "$name" /usr/local/cuda/bin/ncu --profile-from-start off --graph-profiling node --launch-count 1 --filter-mode per-launch-config --kernel-name 'regex:(FlashAttn|device_kernel|fused_moe|flash_fwd|flash_attn|nvjet|gemv|gemm|reshape_and_cache|moe_sum|fused_add_mul_rms|attention_kernel)' --replay-mode kernel --cache-control none --clock-control none --page raw --csv --print-units base --metrics "$metrics" --log-file "$PWD/$dir/counters.csv" "$VP" phase2/engine.py --model "$model" --family "$fam" --mode native --kind ncu --out "$dir" --one --tokens 24 --shapes "${b}x1024" || echo "Failed $name"
 done
done
