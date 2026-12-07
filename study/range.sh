#!/usr/bin/env bash
# Measure the full real model forward, including graph nodes and kernel concurrency.
set -eu
source "$P2/phase2/env.sh"
source study/range_tool.sh
metrics=dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,l1tex__m_xbar2l1tex_read_sectors.sum,sm__ops_path_tensor_src_bf16_dst_fp32.sum,sm__ops_path_tensor_src_fp8.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum
for b in 0 1 2;do
 for cell in llama:decode granite:decode fp8:decode llama:prefill granite:prefill fp8:prefill llama:agent;do
  IFS=: read -r m f <<<"$cell";id=range_${m}_${f}_$b;dir=phase2/raw/$id
  [[ ! -f $dir/done.json ]] || continue
  TMPDIR="$PWD/local/tmp" OUT=$dir python3 phase2/guarded.py "$id" "$NCU_RANGE" --replay-mode app-range --cache-control none --clock-control none --page raw --csv --print-units base --metrics "$metrics" --log-file "$PWD/$dir/counters.csv" "$VP" study/serve.py "$m" range "$b" --focus "$f" || { echo "failed $id"; exit 1; }
 done
done
