"""Put on PYTHONPATH by the node daemon for guest commands (PAOD_AUTOPATCH=1 or wrap).

When the benchmark harness imports its timing module, the module's CUDA-event timing function is replaced
by the windowed one (paod_kb.install, PAOD_AUTOPATCH=1), or wrapped so that readings from windows that were not
clean are replaced by readings of trials run again (paod_kb.install_checked, PAOD_AUTOPATCH=wrap, with automatic
windowing). The harness and the command line stay as they are. A sitecustomize that would have been found without us
is run afterwards.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_MODE = os.environ.get("PAOD_AUTOPATCH")

if _MODE in ("1", "wrap"):
    import importlib.abc

    _TARGETS = {"kernelbench.timing", "src.timing"}
    sys.path.append(os.path.dirname(_HERE))                 # paod.py, paod_kb.py

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name not in _TARGETS:
                return None
            for f in sys.meta_path:
                if f is self or not hasattr(f, "find_spec"):
                    continue
                spec = f.find_spec(name, path, target)
                if spec is None or spec.loader is None:
                    continue
                loader_exec = spec.loader.exec_module

                def exec_module(module, _exec=loader_exec):
                    _exec(module)
                    try:
                        import paod_kb
                        (paod_kb.install_checked if _MODE == "wrap" else paod_kb.install)(module)
                    except Exception as e:  # noqa: BLE001  never break the harness
                        print(f"paod: could not patch {module.__name__}: {e!r}", file=sys.stderr)

                spec.loader.exec_module = exec_module
                return spec
            return None

    sys.meta_path.insert(0, _Finder())

# a sitecustomize of the environment itself still runs
try:
    import importlib.machinery
    _spec = importlib.machinery.PathFinder.find_spec("sitecustomize", [p for p in sys.path if os.path.abspath(p or ".") != _HERE])
    if _spec is not None and _spec.loader is not None and os.path.abspath(os.path.dirname(_spec.origin or "")) != _HERE:
        _m = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_m)
except Exception:  # noqa: BLE001
    pass
