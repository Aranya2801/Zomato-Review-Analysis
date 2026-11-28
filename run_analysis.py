#!/usr/bin/env python3
"""Re-run every experiment in order and regenerate results/.

    python run_analysis.py            # everything (~6-7 min on a laptop CPU)
    python run_analysis.py 03 05      # only some of them
"""
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parent / "experiments"
scripts = sorted(p for p in EXP.glob("0*.py"))
wanted = sys.argv[1:]
if wanted:
    scripts = [p for p in scripts if any(p.name.startswith(w) for w in wanted)]

for p in scripts:
    print(f"\n=== {p.name} ===", flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, p.name], cwd=EXP)
    if r.returncode != 0:
        sys.exit(f"{p.name} failed (exit {r.returncode})")
    print(f"({time.time() - t0:.0f}s)")
