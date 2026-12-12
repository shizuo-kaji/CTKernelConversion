"""Allow running via `python -m ct_kernel_conversion`."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
