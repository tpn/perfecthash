# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Skip just the hardware CTests when the runtime reports no GPU."""
import runpy
import sys

import ph_bpe

if __name__ == "__main__":
    if not ph_bpe.cuda_available():
        sys.exit(77)
    sys.argv.pop(0)
    runpy.run_path(sys.argv[0], run_name="__main__")
