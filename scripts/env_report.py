#!/usr/bin/env python
"""Record the software and hardware used for the experiments (for the paper's reproducibility
statement). Usage: python scripts/env_report.py > <outputs root>/ENVIRONMENT.txt"""
import importlib
import platform
import subprocess
import sys

print(f"python {sys.version.split()[0]} on {platform.platform()}")
for pkg in ["numpy", "pandas", "scipy", "sklearn", "torch", "xgboost", "pyarrow", "matplotlib"]:
    try:
        m = importlib.import_module(pkg)
        print(f"{pkg} {getattr(m, '__version__', '?')}")
    except ImportError:
        print(f"{pkg} not installed")
try:
    import torch
    if torch.cuda.is_available():
        print(f"cuda {torch.version.cuda}; gpu {torch.cuda.get_device_name(0)}")
    else:
        print("cuda not available")
except ImportError:
    pass
try:
    print(subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or "git: n/a")
except OSError:
    print("git: n/a")
