"""Rebuild the release on CPU from a clean checkout and verify the resulting artifacts."""
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
steps=[("package_raw.py","unpack"),("analyze_history.py",),("historical_cupti.py",),("analyze_host_lists.py",),
       ("summarize.py",),("lifecycle_plot.py",),("analyze_micro.py",),("live_cupti.py",),("diagnostics.py",),
       ("request_effects.py",),("stages.py",),("transfer_figure.py",),("notice_path.py",),("cohort_results.py",),("profile_report.py",),
       ("live_report.py",),("interpret.py",),("additional_results.py",),("decision.py",),("boundary_results.py",),("render.py",),("validate.py",),
       ("status_header.py",),("render.py",),("validate.py",)]
for name,*args in steps:
    subprocess.run([sys.executable,str(root/"src"/name),*args],cwd=root,check=True)
