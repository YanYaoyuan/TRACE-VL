#!/data/yyy/TRACE-VL/.venv/bin/python
"""Executable resource-only stand-in for MODEL_PYTHON; accepts old -B script args."""
import importlib.util
import sys

from deadline_adapter import RUNTIME, authenticate, runtime_class, wrapper_arguments


def main():
    authenticate()
    script, arguments = wrapper_arguments(sys.argv[1:])
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(RUNTIME))
    spec = importlib.util.spec_from_file_location("resource_deadline_frozen_" + script.stem, script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.Runtime = runtime_class(module.Runtime)
    sys.argv = [str(script), *arguments]
    module.main()


if __name__ == "__main__":
    main()
