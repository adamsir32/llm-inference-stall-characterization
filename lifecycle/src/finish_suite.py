"""Continue the finite campaign after its first pass, preserving every completed condition."""
import os
from pathlib import Path
import subprocess
import sys
import time

root=Path.cwd()
# The first queue writes this marker only after processing all scheduled families.
first=root/"raw/queue-exit.json"
while not first.exists():
    time.sleep(60)
subprocess.run([sys.executable,"-u","src/run_suite.py"],check=True)
subprocess.run([sys.executable,"-u","src/extra_profiles.py"],check=True)
# Export Nsight traces on CPU; the database and binary remain server-side.
for rep in sorted((root/"raw").glob("*-nsys/*/*.nsys-rep")):
    db=(root/"private"/(rep.parent.parent.name+"-"+rep.parent.name+".sqlite"))
    if not db.exists():
        subprocess.run(["/usr/local/cuda/bin/nsys","export","--type","sqlite","--output",str(db),str(rep)],check=True)
    subprocess.run([sys.executable,"src/nsys_windows.py",str(db),str(rep.parent)],check=True)
(root/"private/secondary-pass-finished").write_text(str(time.time())+"\n")
