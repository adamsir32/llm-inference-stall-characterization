#!/usr/bin/env bash
set -euo pipefail
for step in ledger measure counters kernel_math attention_analysis alias_analysis surfaces auxiliary baselines heldout coverage figures report verify;do
  python3 "study/$step.py"
done
