"""Management CLI. Both Web and CLI submit to the same daemon."""
import runpy
if __name__ == "__main__":
    runpy.run_module("ipc_v2", run_name="__main__")
