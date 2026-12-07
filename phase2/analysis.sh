#!/usr/bin/env bash
set -euo pipefail
for step in analyze previous_gaps graph_analysis control_ledger sgledger recovery_analysis peer_analysis kernel_analysis figures report;do
  python3 "phase2/$step.py"
done
