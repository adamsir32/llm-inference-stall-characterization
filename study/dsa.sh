#!/usr/bin/env bash
set -euo pipefail
: "${DSA:?previous DSA environment}" "${DSAPY:?matching Python}"
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$(dirname "$DSAPY"):$PATH"
export PYTHONPATH="$DSA/local/dg:$DSA/local/fi:${PYTHONPATH:-}" FLASHINFER_WORKSPACE_BASE="$PWD/local/fi_cache"
export DG_JIT_CACHE_DIR="$PWD/local/dsa_dgcache" TRITON_CACHE_DIR="$PWD/local/dsa_triton" TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=4 OMP_NUM_THREADS=1
for d in deps sgbuild;do [[ -e local/$d ]] || ln -s "$DSA/local/$d" "local/$d";done
[[ -d local/fi_cache ]] || cp -aL "$DSA/local/fi_cache" local/fi_cache
for b in 0 1 2;do
 id=dsa_chain_$b;dir=phase2/raw/$id;[[ ! -f $dir/done.json ]] || continue
 OUT="$dir" python3 phase2/guarded.py "$id" "$DSAPY" study/dsa/recheck.py "$b" || echo "failed $id"
done
