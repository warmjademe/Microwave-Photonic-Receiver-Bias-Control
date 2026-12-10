"""Fit the training-only candidate and select settings on the validation split."""
import subprocess
import sys
from pathlib import Path


if __name__ == "__main__":
    entry = Path(__file__).with_name("validation_protocol.py")
    for stage in ("fit", "select"):
        subprocess.run([sys.executable, str(entry), stage, *sys.argv[1:]], check=True)
