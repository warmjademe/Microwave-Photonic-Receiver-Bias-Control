"""Use frozen settings and pre-decision test observations to select currents."""
import subprocess
import sys
from pathlib import Path


if __name__ == "__main__":
    entry = Path(__file__).with_name("validation_protocol.py")
    subprocess.run([sys.executable, str(entry), "decide", *sys.argv[1:]], check=True)
