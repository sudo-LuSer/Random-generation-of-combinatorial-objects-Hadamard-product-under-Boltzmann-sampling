"""Compatibility entry point.

The maintained implementation is python_code.sportiello_algorithm.
This file name is retained for existing links and scripts.
"""

try:
    from .sportiello_algorithm import main
except ImportError:
    from sportiello_algorithm import main

if __name__ == "__main__":
    raise SystemExit(main())
