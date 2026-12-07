#!/usr/bin/env bash
# Per-family selection keeps a failed library GEMM replay from suppressing other observations.
set -u
mkdir -p local/ncu_tmp
export TMPDIR="$PWD/local/ncu_tmp"
metrics=$(sed -n 's/^metrics=//p' phase2/ncu.sh)
for entry in granite:expert:fused_moe_kernel llama:dense:nvjet llama:attention:FlashAttnFwd llama:kv:reshape_and_cache granite:norm:rms_norm;do
 IFS=: read -r fam class regex <<<"$entry"
 model=$LLAMA; [[ $fam != granite ]] || model=$GRANITE
 for block in 0 1 2;do
  n=ncu_eager_${fam}_${class}_$block
  [[ -z ${P2_NCU_ONLY:-} || $n == "$P2_NCU_ONLY" ]] || continue
  dir=phase2/raw/$n
  [[ ! -f $dir/done.json ]] || continue
  mkdir -p "$dir"
  OUT="$dir" python3 phase2/guarded.py "$n" /usr/local/cuda/bin/ncu --profile-from-start off --kernel-name-base demangled --kernel-name "regex:$regex" --launch-count 1 --cache-control none --clock-control none --page raw --csv --print-units base --metrics "$metrics" --log-file "$PWD/$dir/counters.csv" "$VP" phase2/engine.py --model "$model" --family "$fam" --mode eager --kind ncu --out "$dir" --block "$block" --one --tokens 24 --shapes 8x1024 || echo "Failed $n"
 done
done
