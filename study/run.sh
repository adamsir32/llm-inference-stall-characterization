#!/usr/bin/env bash
set -euo pipefail
: "${P2:?phase 2 run directory}" "${BASE:?Phase 1 environments}" "${GRANITE:?}" "${LLAMA:?}"
source "$P2/phase2/env.sh"
mkdir -p local/attempts phase2/raw
[[ -f guard.py ]] || cp "$P2/guard.py" .
[[ -f phase2/guarded.py ]] || cp "$P2/phase2/guarded.py" phase2/
[[ -f local/collector13.so ]] || cp "$P2/local/collector13.so" local/
run() {
  local model=$1 kind=$2 block=$3 id=${1}_${2}_${3} dir=phase2/raw/${1}_${2}_${3}
  [[ ! -f $dir/done.json ]] || return 0
  OUT="$dir" python3 phase2/guarded.py "$id" "$VP" study/serve.py "$model" "$kind" "$block" || echo "failed $id"
}
for b in 0 1 2; do
  if ((b==1)); then mods=(fp8 llama granite); else mods=(granite llama fp8); fi
  for m in "${mods[@]}";do
    case ${1:-all} in
      screen|all) if ((b==1));then run "$m" trace "$b";run "$m" time "$b";else run "$m" time "$b";run "$m" trace "$b";fi ;;
      moe) if [[ $m == granite ]];then run granite routes "$b";run granite cap "$b"; fi;;
    esac
  done
done
