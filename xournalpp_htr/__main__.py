"""``python -m xournalpp_htr``; also the entry script of the binary."""

import os
import sys

from xournalpp_htr.cli import main

if getattr(sys, "frozen", False):
    # The binary leaves out `hf_xet`; this stops `huggingface_hub` warning about it.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

if __name__ == "__main__":
    main()
