"""CPU form of ``check_pme_programs_unchanged.py`` (no Morton runner, no Triton lowering).

Separate file so that it has its own pre-registered sidecar.
"""

from __future__ import annotations

import sys

from check_pme_programs_unchanged import main

if __name__ == "__main__":
    sys.argv.append("--cpu")
    sys.exit(main())
