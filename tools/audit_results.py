"""Independently audit the validation-selected paper results."""
import argparse
from pathlib import Path

from verify_validation import verify


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, action="append", default=[])
    verify(parser.parse_args().paper)
