#!/usr/bin/env bash
set -euo pipefail
: "${P2:?previous Phase 2 run and collector}" "${BASE:?frameworks}" "${LLAMA:?}" "${GRANITE:?}" "${DSA:?DSA dependencies}" "${DSAPY:?DSA Python}"
source "$P2/phase2/env.sh"
bash study/run.sh screen
bash study/run.sh moe
bash study/ncu.sh
bash study/dsa.sh
for b in 0 1 2;do
 id=llama_pages_$b
 [[ ! -f phase2/raw/$id/done.json ]] || continue
 OUT=phase2/raw/$id python3 phase2/guarded.py "$id" "$VP" study/serve.py llama pages "$b"
done
bash study/tiles.sh
bash study/range.sh
bash study/alias.sh
bash study/attention.sh
"$VP" study/environment.py
"$VP" study/inspect_attention.py
python3 study/audit.py
