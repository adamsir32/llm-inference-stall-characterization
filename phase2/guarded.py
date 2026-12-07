"""Use the Phase 1 idle guard and recognize benchmark-owned worker process trees."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import guard

def ancestry(pid,root):
    visited=set()
    while pid>1 and pid not in visited:
        if pid==root:return True
        visited.add(pid)
        try:
            fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
            pid=int(fields[1])
        except (FileNotFoundError,ProcessLookupError,PermissionError):break
    return False

original=guard.others
def others(root,marker,owned):
    for pid in guard.pids():
        if ancestry(pid,root):
            try:
                start=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
                owned.add((pid,start))
            except (FileNotFoundError,ProcessLookupError):pass
    return original(root,marker,owned)
guard.others=others
if __name__=='__main__':guard.run(sys.argv[1],sys.argv[2:])
