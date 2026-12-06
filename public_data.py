"""Remove local executable locations from NCU headers. Keep the original digest and every counter."""
from pathlib import Path
import re,hashlib,csv
dst=Path('results/ncu');manifest=dst/'original_sha256.csv'
rows={}
if manifest.exists():
    with manifest.open(newline='') as f:rows={r['file']:r['original_sha256'] for r in csv.DictReader(f)}
for p in sorted(dst.glob('*.csv')):
    if p==manifest:continue
    data=p.read_bytes();clean=re.sub(br'(==PROF== Connected to process \d+ \()(/[^)\r\n]+)(\))',br'\1python\3',data)
    if p.name not in rows:rows[p.name]=hashlib.sha256(data).hexdigest()
    if clean!=data:p.write_bytes(clean)
with manifest.open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['file','original_sha256']);w.writerows(sorted(rows.items()))
