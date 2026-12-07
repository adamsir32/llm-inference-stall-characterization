"""Read the run ledger and emit a CSV to stdout. No experiment files are changed."""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

def main():
    fields=['attempt','start','end','code','foreign','log_sha256','detail']
    out=csv.DictWriter(sys.stdout,fields,lineterminator='\n')
    out.writeheader()
    for p in sorted(Path('local/attempts').glob('*/status.json')):
        j=json.loads(p.read_text())
        log=p.parent/'log.txt'
        with log.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        detail=''
        if j['code']!=0:
            for line in log.read_text(errors='replace').splitlines():
                if re.search(r'Error:|CUPTI .*ERROR|AssertionError|Segmentation fault|Caught signal|==ERROR==',line):
                    detail=re.sub(r'/[^ ]+','<path>',line[:350])
        out.writerow(dict(attempt=p.parent.name,start=j['start'],end=j['end'],code=j['code'],foreign=j['foreign'],log_sha256=digest,detail=detail))
if __name__=='__main__':main()
