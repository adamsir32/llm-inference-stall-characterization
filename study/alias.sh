#!/usr/bin/env bash
set -eu
source "$P2/phase2/env.sh"
source study/range_tool.sh
metrics=dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,l1tex__m_xbar2l1tex_read_sectors.sum,sm__ops_path_tensor_src_bf16_dst_fp32.sum,gpu__time_duration.sum
for b in 0 1 2;do
 for k in alias aliast;do
  id=llama_${k}_$b;dir=phase2/raw/$id;[[ ! -f $dir/done.json ]] || continue
  OUT=$dir python3 phase2/guarded.py "$id" "$VP" study/serve.py llama "$k" "$b" || echo "failed $id"
 done
 for f in shared private;do
  id=range_llama_${f}_$b;dir=phase2/raw/$id;[[ ! -f $dir/done.json ]] || continue
  reserve_range "$dir"
  TMPDIR="$PWD/local/tmp" OUT=$dir python3 phase2/guarded.py "$id" "$NCU_RANGE" --replay-mode app-range --cache-control none --clock-control none --page raw --csv --print-units base --metrics "$metrics" --log-file "$PWD/$dir/counters.csv" "$VP" study/serve.py llama aliasrange "$b" --focus "$f" || echo "failed $id"
 done
done
