"""Only attached to the dedicated SGLang profiling subprocess tree."""
import os,sys
from pathlib import Path
if os.environ.get('STALL_SGL_WORKER_TRACE') and Path(sys.prefix)==Path(os.environ['SP']).parent.parent:
    if os.environ.get('STALL_SGL_MODE')=='decode':
        import sgdecode
        sgdecode.install()
    else:
        import sghooks
        sghooks.install()
