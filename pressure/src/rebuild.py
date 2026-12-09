"""Reconstruct every derived table, figure and both report formats from the release archives."""
from pathlib import Path
import subprocess
import sys
src=Path(__file__).resolve().parent
for step in ("unpack","trace_analysis","tail_analysis","reuse_lifetime","restore_mix","burst_analysis","hardware_analysis","output_interaction","counterfact_trace","host_analysis","stage_analysis","fixed_control_analysis","layout_analysis","comparisons","protocol_pairs","reservation_interaction","preset_pairs","oracle_cache","figures","report","validate"):
    subprocess.run([sys.executable,str(src/(step+".py"))],cwd=src.parent,check=True)
