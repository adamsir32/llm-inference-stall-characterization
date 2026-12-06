"""Import previously measured controls from published workspaces. Store checksums on every file."""
import csv,hashlib,shutil,sys
from pathlib import Path
from ledger import write
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('..')
srcs=[
    ('cpu','agent-cpu-gpu-dag','d0a6dc66d9ea094034d4ff7394095f57dd20ca95','results',['waves.csv','formal_summary.csv','trace_summary.csv','linux_submit_steps.csv','p2_joint_contrasts.csv']),
    ('dma','decode-kv-dma','61aefbe30cc7f502b88ef5c0ebcb50ad9c8613c6','tables',['profile_step.csv','tune_paired.csv','matrix_dma_solo.csv']),
    ('agent','fine-grained/delivery','fine-grained delivery','data',['CPU_SESSION.csv','CODING_SESSION.csv','CPU_WAIT_BREAKDOWN.csv']),
    ('ops','fine-grained/github-operator-times','2e0a77120a3bf00c6e108370d55c2a6e7f65cfe8','reports/operator_times',['gpu_complete_steps.csv','serving_cpu.csv']),
    ('cta','request-early','ff9aa73216ebd4bb2e94be8e3a44ef80e73c4120','results/maps',['cta.csv.gz','group_ready.csv'])]
rows=[]
for label,d,rev,folder,files in srcs:
    # Some historical agent inputs are identified by a file digest in the manifest.
    for f in files:
        src=root/d/folder/f;dest=Path('reference')/label/f;dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(src,dest);rows.append(dict(label=label,source=str(Path(d,folder,f).as_posix()),revision=rev,file=dest.as_posix(),sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
write('reference/manifest.csv',rows)
