#!/usr/bin/env bash
set -eu
source "$P2/phase2/env.sh"
for b in 0 1 2;do
 for k in routes tile32 tile128;do
  id=granite_${k}_$b;dir=phase2/raw/$id
  [[ ! -e $dir/done.json ]] || continue
  if [[ -d $dir ]];then mv "$dir" "${dir}_partial_$(date +%s%N)";fi
  OUT="$dir" python3 phase2/guarded.py "$id" "$VP" study/serve.py granite "$k" "$b" || echo "failed $id"
 done
done
