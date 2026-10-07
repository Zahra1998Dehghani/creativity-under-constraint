#!/usr/bin/env python3
"""Run omega_method_judge_api.py in-process over every method-tagged syn/ file.

Files already in mjudge/ are skipped. omega_common reads BENCH at import time,
so one process handles one benchmark.

Usage:
    BENCH=omega     python3 drat/scripts/mjudge_api_sweep.py
    BENCH=omnimath  python3 drat/scripts/mjudge_api_sweep.py
"""
import glob, os, sys
from pathlib import Path
import pandas as pd

BENCH = os.environ.get("BENCH")
if BENCH not in ("omega", "omnimath"):
    raise SystemExit("set BENCH=omega or BENCH=omnimath (one process per bench)")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omega_method_judge_api as A
from omega_method_judge import METHOD_TAGS

ROOT = "drat/outputs"

for bench in [BENCH]:
    files = sorted(glob.glob(f"{ROOT}/{bench}/syn/*.xlsx"))
    todo = []
    for f in files:
        try:
            v = pd.read_excel(f, usecols=["variant"], nrows=1)["variant"].iloc[0]
        except Exception as e:
            print(f"[sweep] skip (unreadable) {f}: {e}")
            continue
        if str(v) not in METHOD_TAGS:
            continue
        out = f"{ROOT}/{bench}/mjudge/{os.path.basename(f)}"
        if os.path.exists(out):
            continue
        todo.append((f, out))
    print(f"[sweep] {bench}: {len(files)} syn files, {len(todo)} method-tagged and not yet judged")
    for i, (resp, out) in enumerate(todo, 1):
        print(f"[sweep] ({i}/{len(todo)}) {resp}", flush=True)
        sys.argv = ["omega_method_judge_api.py", "--responses", resp, "--out", out]
        try:
            A.main()
        except SystemExit as e:
            if e.code not in (0, None):
                print(f"[sweep] !! exited {e.code} on {resp}")
        except Exception as e:
            print(f"[sweep] !! FAILED {resp}: {e}")

print("[sweep] done")
