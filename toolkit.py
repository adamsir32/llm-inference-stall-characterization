"""Extract official signed-repository CUDA toolkit component archives under this experiment."""
import gzip,hashlib,urllib.request,subprocess,concurrent.futures
from pathlib import Path
root=Path('local');url='https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/'
archive=root/'nv-packages.gz'
if not archive.exists():urllib.request.urlretrieve(url+'Packages.gz',archive)
meta={}
for block in gzip.decompress(archive.read_bytes()).decode().split('\n\n'):
    r=dict(line.split(': ',1) for line in block.splitlines() if ': ' in line)
    if 'Package' in r:meta[r['Package']]=r
names=['cuda-nvcc-13-0','cuda-crt-13-0','cuda-nvvm-13-0','libnvvm-13-0','cuda-cccl-13-0','cuda-cudart-13-0','cuda-cudart-dev-13-0','cuda-driver-dev-13-0','cuda-nvrtc-dev-13-0','cuda-nvrtc-13-0','libcurand-dev-13-0']
def get(name):
    r=meta[name];p=root/Path(r['Filename']).name
    if not p.exists():urllib.request.urlretrieve(url+r['Filename'].removeprefix('./'),p)
    with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==r['SHA256']
    return p
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    for p in pool.map(get,[n for n in names if n in meta]):
        subprocess.run(['dpkg-deb','-x',p,'local/toolkit'],check=True);print(p.name,flush=True)
