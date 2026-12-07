"""Environment check for the preprocessing pipeline.

Prints the OS, the Python version, the versions of the required packages,
the available LAZ decompression backends and whether an NVIDIA GPU is visible.
Exits with an error if a required package is missing.

Usage (from the project root, with the `adl-lidar` environment active):

    python preprocessing/00_check_env.py
"""

import importlib.metadata
import platform
import shutil
import subprocess
import sys

# Distribution names of the packages listed in requirements.txt.
REQUIRED_PACKAGES = [
    "laspy", "lazrs", "rasterio", "numpy", "pandas", "matplotlib", "requests", "tqdm",
    "torch", "torchvision",
]


def package_version(name):
    """Return the installed version of a package, or None if it is not installed."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def laz_backends():
    """Return the names of the LAZ backends laspy can use (empty list = cannot read .laz)."""
    import laspy
    return [backend.name for backend in laspy.LazBackend.detect_available()]


def gpu_info():
    """Return name and memory of the NVIDIA GPU(s) via nvidia-smi, or None if there is none."""
    if shutil.which("nvidia-smi") is None:
        return None
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    return result.stdout.strip() or None


def main():
    """Print the environment report and exit with an error if packages are missing."""
    print(f"OS:      {platform.platform()}")
    print(f"Python:  {sys.version.split()[0]}  ({sys.executable})")
    print(f"GPU:     {gpu_info() or 'no NVIDIA GPU found (CPU only)'}")

    print("Packages:")
    missing = []
    for name in REQUIRED_PACKAGES:
        version = package_version(name)
        print(f"  {name:<12} {version or 'MISSING'}")
        if version is None:
            missing.append(name)
    if missing:
        sys.exit(f"Missing packages: {', '.join(missing)} -> run: pip install -r requirements.txt")

    print(f"LAZ backends: {laz_backends() or 'NONE (cannot read .laz files)'}")
    print("OK: all required packages are installed.")


if __name__ == "__main__":
    main()
