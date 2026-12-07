#!/usr/bin/env bash
# Unpack the matching NCU under this experiment only. Run from its root.
set -euo pipefail
dest="$PWD/local/ncu13-tool"
mkdir -p "$dest"
cd "$dest"
pkg=nsight-compute-2025.3.1_2025.3.1.4-1_amd64.deb
sum=e2d393e1a0ba7ae1c983b1062f6494a8e85a98c987503f71bb73cc615aafe512
if [[ ! -f package.deb ]];then
    curl -fL --retry 2 "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/$pkg" -o package.deb
fi
echo "$sum  package.deb" | sha256sum --check -
if [[ ! -x installed/opt/nvidia/nsight-compute/2025.3.1/ncu ]];then
    dpkg-deb --extract package.deb installed
fi
installed/opt/nvidia/nsight-compute/2025.3.1/ncu --version
