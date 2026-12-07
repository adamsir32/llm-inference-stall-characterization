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
python3 phase2/export_traces.py
python3 phase2/audit_runs.py > local/phase2_attempts.csv
python3 phase2/release.py phase2/raw local/public-export --audit local/phase2_attempts.csv
bash phase2/analysis.sh
