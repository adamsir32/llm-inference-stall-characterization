"""Run the isolated runtime variant identified on a dedicated ablation branch."""
import argparse
import json
from pathlib import Path
from services import run
p=argparse.ArgumentParser()
p.add_argument("--pr",choices=["65519","66511","69923","70741"])
p.add_argument("--rep",type=int,required=True)
p.add_argument("--profile",action="store_true")
a=p.parse_args()
selected=a.pr
if selected is None:
    manifest=Path(__file__).resolve().parents[1]/"ABLATION.json"
    if not manifest.exists():p.error("choose --pr or check out a dedicated ablation branch")
    selected=str(json.loads(manifest.read_text())["number"])
run(a.rep,"pr"+selected,24,12,[(8,-3,0,0)],int(a.profile))
