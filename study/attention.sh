#!/usr/bin/env bash
set -eu
source "$P2/phase2/env.sh"
export MAX_JOBS=4
for block in 0 1 2;do
  case "$block" in
    0) modes=(fa3 fi_tc fi_simt);;
    1) modes=(fi_tc fi_simt fa3);;
    2) modes=(fi_simt fa3 fi_tc);;
  esac
  for arm in "${modes[@]}";do
    phases=(scanattn)
    if [[ "$block" == 0 ]];then phases+=(scantrace);fi
    for mode in "${phases[@]}";do
      id="attn_${arm}_${mode}_$block";dir="phase2/raw/$id"
      [[ ! -f "$dir/done.json" ]] || continue
      if [[ -d "$dir" ]];then mv "$dir" "${dir}_partial_$(date +%s%N)";fi
      OUT="$dir" WORK_ATTN_ARM="$arm" python3 phase2/guarded.py "$id" "$VP" study/serve.py llama "$mode" "$block" || echo "incomplete $id"
    done
  done
done
