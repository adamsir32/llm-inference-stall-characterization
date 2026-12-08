"""Install version-specific observers only after the respective vLLM module loads."""
import os
import sys
from importlib.machinery import PathFinder

# This installed Python omits the wrapper for Linux memfd_create. Call libc with
# the same arguments, return value and errno semantics as the standard wrapper.
if not hasattr(os,"memfd_create") and sys.platform=="linux":
    import ctypes
    _create=ctypes.CDLL(None,use_errno=True).memfd_create
    _create.argtypes=[ctypes.c_char_p,ctypes.c_uint]
    _create.restype=ctypes.c_int
    def memfd_create(name,flags=1):
        fd=_create(os.fsencode(name),flags)
        if fd<0:
            error=ctypes.get_errno()
            raise OSError(error,os.strerror(error))
        return fd
    os.memfd_create=memfd_create

if os.getenv("KV_EVENT_DIR"):
    from kvhooks import installers
    class ObserveImports:
        def find_spec(self, fullname, path=None, target=None):
            if fullname not in installers:
                return None
            spec = PathFinder.find_spec(fullname, path)
            execute = spec.loader.exec_module
            def load(module):
                execute(module)
                installers[fullname](module)
            spec.loader.exec_module = load
            return spec
    sys.meta_path.insert(0, ObserveImports())
