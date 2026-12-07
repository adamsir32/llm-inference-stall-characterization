"""Read the run ledger and emit a CSV to stdout. No experiment files are changed."""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

def main():
    fields=['attempt','start','end','code','foreign','log_sha256','cupti_flushes','cupti_dropped_max','detail']
    out=csv.DictWriter(sys.stdout,fields,lineterminator='\n')
    out.writeheader()
    for p in sorted(Path('local/attempts').glob('*/status.json')):
        j=json.loads(p.read_text())
        log=p.parent/'log.txt'
        with log.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        detail=''
        lines=log.read_text(errors='replace').splitlines()
        drops=[int(v) for line in lines for v in re.findall(r'CUPTI dropped records: (\d+)',line)]
        if j['code']!=0:
            for line in lines:
                if re.search(r'Error:|CUPTI .*ERROR|AssertionError|Segmentation fault|Caught signal|==ERROR==',line):
                    detail=re.sub(r'/[^ ]+','<path>',line[:350])
        out.writerow(dict(attempt=p.parent.name,start=j['start'],end=j['end'],code=j['code'],foreign=j['foreign'],log_sha256=digest,cupti_flushes=len(drops),cupti_dropped_max=max(drops,default=''),detail=detail))
if __name__=='__main__':main()
