r"""One command for the whole experiment: baseline -> quantize -> compare.

Edit a value in scripts/config.py (for example NUM_IMAGES = 200, or QUANT_DTYPE = "float16"),
then run, from the repo root:
    .\.venv\Scripts\python.exe scripts\run_all.py

Each script reads the same config.py, so all three use the same settings. Stops at the first
script that fails. With NUM_IMAGES set, results go to folders ending in _n<NUM_IMAGES>, so the
full 1,000-image results are never overwritten.
"""

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

for script in ("baseline.py", "quantize.py", "compare.py"):
    print(f"\n######## {script} ########", flush=True)
    t0 = time.perf_counter()
    result = subprocess.run([sys.executable, os.path.join(HERE, script)])
    if result.returncode != 0:
        sys.exit(f"{script} failed with exit code {result.returncode}; stopping.")
    print(f"######## {script} done in {time.perf_counter() - t0:.0f} s ########", flush=True)
