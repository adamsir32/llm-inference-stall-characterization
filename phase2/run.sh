#!/usr/bin/env bash
# Execute from the root of a fresh clone or worktree on a single idle H100.
set -euo pipefail
source phase2/env.sh
"$VP" phase2/environment.py
"$VP" phase2/source_index.py
"$VP" phase2/fetch_dense.py
bash phase2/build_collector.sh
printf '%s\n' 'granite native normal 0 1x1024,4x1024,8x1024,16x1024,32x1024,4x3968 128' > local/granite_first.txt
python3 phase2/schedule.py local/granite_first.txt
python3 phase2/schedule.py phase2/direct.txt
bash phase2/micro.sh
bash phase2/extra.sh
bash phase2/final.sh
python3 phase2/schedule.py phase2/cta_jobs.txt
python3 phase2/schedule.py phase2/recover.txt
python3 phase2/schedule.py phase2/host_controls.txt
bash phase2/sgdecode.sh
bash phase2/eager_counters.sh
bash phase2/kv_cupti13.sh
python3 phase2/schedule.py phase2/probes.txt
python3 phase2/schedule.py phase2/fast_controls.txt
bash phase2/private_summary.sh
python3 phase2/schedule.py phase2/coverage.txt
python3 phase2/export_traces.py
python3 phase2/audit_runs.py > local/phase2_attempts.csv
# Validate the sanitized export in a separate report tree and preserve all native traces.
report_root=$(mktemp -d "$PWD/local/public-report-XXXXXXXX")
python3 phase2/release.py phase2/raw "$report_root/phase2" --audit local/phase2_attempts.csv
cp phase2/*.py phase2/*.sh phase2/*.md "$report_root/phase2/"
ln -s "$PWD/results" "$report_root/results"
ln -s "$PWD/tables" "$report_root/tables"
(
  cd "$report_root"
  bash phase2/analysis.sh
  python3 phase2/verify.py
)
echo "Verified report: $report_root/phase2/REPORT.md"
