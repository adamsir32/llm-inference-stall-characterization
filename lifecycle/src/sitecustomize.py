"""Install version-specific observers only after the respective vLLM module loads."""
import os
import sys
from importlib.machinery import PathFinder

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
