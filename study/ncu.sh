#!/usr/bin/env bash
set -euo pipefail
source "$P2/phase2/env.sh"
metrics=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__m_xbar2l1tex_read_bytes_mem_global_op_tma_ld.sum,lts__t_sector_hit_rate.pct,sm__cycles_active.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__ops_path_tensor_src_bf16_dst_fp32.sum,sm__ops_path_tensor_src_fp8.sum,sm__inst_executed_pipe_tensor.sum,launch__waves_per_multiprocessor,launch__registers_per_thread,launch__shared_mem_per_block_allocated,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct
mkdir -p local/tmp
for b in 0 1 2;do
 for config in llama:decode:qkv fp8:decode:qkv granite:decode:expert llama:prefill:qkv fp8:prefill:qkv granite:prefill:expert llama:decode:attention llama:prefill:attention;do
   IFS=: read -r model focus family <<<"$config"
   id=ncu_${model}_${focus}_${family}_$b;dir=phase2/raw/$id;[[ ! -f $dir/done.json ]] || continue
   extra=();region=model
   case "$family" in
     qkv) region=self_attn.qkv_proj;max=6 ;;
     expert) extra=(--kernel-name regex:fused_moe_kernel);max=2 ;;
     attention) extra=(--kernel-name 'regex:FlashAttnFwd|flash_fwd|flash_fwd_kernel|fmha_fwd');max=1 ;;
   esac
   TMPDIR="$PWD/local/tmp" OUT=$dir PROFILE_REGION=$region python3 phase2/guarded.py "$id" /usr/local/cuda/bin/ncu --profile-from-start off --kernel-name-base demangled "${extra[@]}" --launch-count "$max" --cache-control none --clock-control none --page raw --csv --print-units base --metrics "$metrics" --log-file "$PWD/$dir/counters.csv" "$VP" study/serve.py "$model" ncu "$b" --focus "$focus" || echo "failed $id"
 done
done
