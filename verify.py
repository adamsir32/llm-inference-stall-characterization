"""Reject broken hashes, overlapping/omitted device time, missing workloads or missing figures."""
import argparse,csv,gzip,hashlib,json,re
from collections import defaultdict
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--raw',action='store_true');a=p.parse_args()
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with (gzip.open if str(p).endswith('.gz') else open)(p,'rt',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def path_ok(name):return Path(name).is_file()
for r in rows('reference/manifest.csv'):assert sha(Path(r['file']))==r['sha256'],r['file']
for line in Path('RAW_SHA256SUMS').read_text().splitlines():
    h,n=line.split('  ',1);assert sha(Path(n))==h,n
if a.raw:print('All source measurement and historical reference hashes verified.');quit()
tab=Path('tables')
def data(n):return rows(tab/n)
def close(x,y,tol=.00001):return abs(x-y)<=tol
for r in data('device_ledger.csv'):
    assert close(float(r['wall_ms']),sum(float(r[k]) for k in ['compute_only','transfer_only','compute+transfer','no_observed_activity'])),r
http=data('serving_device.csv')
assert len({(r['model'],r['framework']) for r in http})==4
for r in http:assert close(float(r['window_ms']),sum(float(r[k]) for k in ['compute','transfer','compute+transfer','no_observed_activity']))
for r in data('serving_waves.csv'):assert int(r['n'])==9,r
for r in data('http_restore.csv'):
    assert int(r['n'])==9 and int(float(r['donor_equal']))==1
assert len(data('http_restore.csv'))==8
for r in data('dma4_trials.csv'):assert r['matching']=='True'
assert len(data('dma4_trials.csv'))==36 and len(data('restore_policy_trials.csv'))==72
for r in data('restore_policy_trials.csv'):assert r['matches_default']=='1' and r['all_sha_match']=='1'
for r in data('mechanism_hashes.csv'):assert int(r['unique_signatures'])==1,r
for r in data('alignment.csv'):assert 0<=float(r['max_abs_error_ns'])<10000
for r in data('native_restore_trials.csv'):assert int(r['donor_equal'])==1 and int(r['peer_mismatch'])==0
for src in ['REPORT.md','README.md','REPRODUCE.md']:
    text=Path(src).read_text(encoding='utf-8')
    for dest in re.findall(r'\]\(([^\s)]+)\)',text):
        if dest.startswith(('http:','https:','#')):continue
        assert Path(dest).exists(),(src,dest)
page=Path('index.html').read_text(encoding='utf-8')
images=re.findall(r'<img[^>]+src="([^"]+)"',page)
assert len(images)>=4 and all(x.startswith('data:image/png;base64,') for x in images)
assert '通知至准入' in page and '生产多进程' in page
print(f'Validated raw hashes, cross-model ledgers, {len(http)} services/model profiles, 72 HTTP restore waves and {len(images)} embedded figures.')
