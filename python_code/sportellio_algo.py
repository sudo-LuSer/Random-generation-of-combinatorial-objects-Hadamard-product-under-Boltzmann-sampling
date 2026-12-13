"""Compatibility entry point.

The maintained implementation is python_code.sportiello_algorithm.
This incomplete historical file is retained as a safe command-line alias.
"""

try:
    from .sportiello_algorithm import main
except ImportError:
    from sportiello_algorithm import main

if __name__ == "__main__":
    raise SystemExit(main())
