# ── build_exe.py ──
# NHS A&E Forecasting System — PyInstaller Build Script
# Paul Obiorah | B01802930 | MSc IT with Data Analytics | University of the West of Scotland | March 2026

"""
Builds NHS_AE_Forecaster_UWS.exe as a standalone --onefile --windowed executable.

Usage:
    python build_exe.py
"""

import os
import sys
import glob
import subprocess
import platform
import tempfile
from datetime import datetime
from pathlib import Path

OUTPUT_NAME = "NHS_AE_Forecaster_UWS"

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except AttributeError:
    pass

HIDDEN_IMPORTS = [
    "tensorflow", "tensorflow.python", "tensorflow.lite",
    "sklearn", "sklearn.ensemble", "sklearn.preprocessing",
    "sklearn.model_selection", "sklearn.metrics",
    "xgboost", "xgboost.sklearn",
    "statsmodels", "statsmodels.tsa.arima.model",
    "statsmodels.tsa.statespace",
    "statsmodels.graphics.tsaplots",
    "matplotlib", "matplotlib.backends.backend_tkagg",
    "matplotlib.pyplot", "matplotlib.ticker",
    "pandas", "pandas.io.formats.style",
    "numpy", "numpy.core",
    "openpyxl", "openpyxl.styles",
    "scipy", "scipy.stats", "scipy.signal",
    "tkinter", "tkinter.ttk", "tkinter.filedialog",
    "tkinter.messagebox",
    "zipfile", "pathlib", "json", "threading",
    "seaborn",
]

COLLECT_ALL = [
    "tensorflow", "sklearn", "matplotlib",
    "statsmodels", "scipy", "pandas", "numpy",
]

# xgboost collect-all can fail by importing optional test modules
# (e.g., xgboost.testing -> hypothesis). Collect only runtime assets.
COLLECT_DATA = [
    "xgboost",
]

COLLECT_BINARIES = [
    "xgboost",
]

EXCLUDES = [
    "torch",
    "torchvision",
    "torchaudio",
    "transformers",
    "datasets",
    "boto3",
    "botocore",
    "s3transfer",
    "pyarrow",
    "numba",
    "llvmlite",
    "IPython",
    "jupyter",
    "pytest",
    "tensorboard",
    "openvino",
    "dask",
]

def step(msg):
    print(f"\n{'─'*60}")
    print(f"  {msg}")
    print('─'*60)

def fail(msg, hints=None):
    print(f"\n❌  BUILD FAILED")
    print(f"    Reason: {msg}")
    if hints:
        print("\n📋  Fix instructions:")
        for h in hints:
            print(f"    • {h}")
    sys.exit(1)

# ── STEP 0: Sanity checks ─────────────────────────────────────────────────────

step("Checking Python environment")

if platform.architecture()[0] != "64bit":
    fail("32-bit Python detected",
         ["Install Python 3.9+ 64-bit from https://python.org/downloads/",
          "Ensure you are using the 64-bit installer"])

ver = sys.version_info
if ver < (3, 9):
    fail(f"Python {ver.major}.{ver.minor} detected — 3.9+ required",
         ["Upgrade: https://python.org/downloads/"])

print(f"  ✅ Python {ver.major}.{ver.minor}.{ver.micro} 64-bit")

# ── STEP 1: Check required source files ──────────────────────────────────────

step("Checking required files")

for fname in ["app.py", "pipeline.py"]:
    if not Path(fname).is_file():
        fail(f"'{fname}' not found in current directory",
             [f"Ensure {fname} is in the same folder as build_exe.py",
              "Run from the project root directory"])
    print(f"  ✅ {fname} found")

# ── STEP 2: Check PyInstaller ─────────────────────────────────────────────────

step("Checking PyInstaller")

try:
    import PyInstaller
    print(f"  ✅ PyInstaller {PyInstaller.__version__} found")
except ImportError:
    print("  Installing PyInstaller…")
    r = subprocess.run([sys.executable, "-m", "pip", "install",
                        "pyinstaller", "--quiet"])
    if r.returncode != 0:
        fail("Could not install PyInstaller",
             ["Run: pip install pyinstaller",
              "Ensure you have internet access"])

# ── STEP 3: Collect data files ────────────────────────────────────────────────

step("Collecting data files")

data_patterns = ["*.csv", "*.xlsx", "*.xls", "*.json", "*.zip"]
add_data_args = []

for pattern in data_patterns:
    matches = glob.glob(pattern)
    for fpath in matches:
        sep = ";" if platform.system() == "Windows" else ":"
        add_data_args += ["--add-data", f"{fpath}{sep}."]
        print(f"  📄 Bundling: {fpath}")

if not add_data_args:
    print("  ℹ️  No data files found in current directory — skipping --add-data")

# ── STEP 4: Build command ─────────────────────────────────────────────────────

step("Building executable")

# Use a unique local temp work/spec path per run to avoid file locks in synced folders.
run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
build_root = Path(tempfile.gettempdir()) / "NHS_AE_Forecaster_PyInstaller"
work_path = build_root / f"work_{run_id}"
spec_path = build_root / f"spec_{run_id}"
work_path.mkdir(parents=True, exist_ok=True)
spec_path.mkdir(parents=True, exist_ok=True)

cmd = [
    sys.executable, "-m", "PyInstaller",
    "app.py",
    "--onefile",
    "--windowed",
    "--name", OUTPUT_NAME,
    "--clean",
    "--noconfirm",
    "--workpath", str(work_path),
    "--specpath", str(spec_path),
]

# Hidden imports
for hi in HIDDEN_IMPORTS:
    cmd += ["--hidden-import", hi]

# Collect-all packages
for pkg in COLLECT_ALL:
    cmd += ["--collect-all", pkg]

# Collect runtime assets without submodule discovery for sensitive packages
for pkg in COLLECT_DATA:
    cmd += ["--collect-data", pkg]

for pkg in COLLECT_BINARIES:
    cmd += ["--collect-binaries", pkg]

# Exclude unrelated heavyweight packages discovered in the global environment
for pkg in EXCLUDES:
    cmd += ["--exclude-module", pkg]

# Data files
cmd += add_data_args

print(f"\n  Running: {' '.join(cmd[:8])} ... ({len(cmd)} args total)")
print(f"  Work path: {work_path}")
print(f"  Spec path: {spec_path}")
print("\n  This may take 5–15 minutes depending on your system…\n")

result = subprocess.run(cmd, capture_output=False)

# ── STEP 5: Report ────────────────────────────────────────────────────────────

if result.returncode == 0:
    import os
    exe_ext = ".exe" if platform.system() == "Windows" else ""
    exe_path = Path("dist") / f"{OUTPUT_NAME}{exe_ext}"
    if exe_path.exists():
        size_mb = round(exe_path.stat().st_size / (1024 * 1024), 1)
        print(f"\n{'='*60}")
        print(f"  ✅  BUILD SUCCESSFUL")
        print(f"  📦  dist\\{OUTPUT_NAME}{exe_ext} ({size_mb} MB)")
        print(f"{'='*60}")
    else:
        print(f"\n  ✅  Build completed — check dist/ folder for output")
else:
    fail(
        "PyInstaller returned non-zero exit code",
        [
            f"Check {work_path} for warn-*.txt and build logs",
            "TensorFlow DLL errors: ensure Visual C++ Redistributable is installed",
            "  Download: https://aka.ms/vs/17/release/vc_redist.x64.exe",
            "Missing modules: add --hidden-import <module_name> to build_exe.py HIDDEN_IMPORTS list",
            "Large binary: try --onedir mode if --onefile fails",
            "Virtual env conflicts: run in a clean venv:",
            "  python -m venv build_env && build_env\\Scripts\\activate && pip install -r requirements.txt",
        ]
    )
