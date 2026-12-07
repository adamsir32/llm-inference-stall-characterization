#!/usr/bin/env bash
set -euo pipefail
for step in analyze serving_checks previous_gaps graph_analysis edges probe_analysis control_ledger sgledger recovery_analysis peer_analysis private_analysis kernel_analysis figures timeline_figure report;do
  python3 "phase2/$step.py"
done
