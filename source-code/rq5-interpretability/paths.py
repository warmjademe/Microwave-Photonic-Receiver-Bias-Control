"""Public release inputs and local, disposable analysis outputs."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]
TEST_RESULTS = ROOT / "results/test"
EVIDENCE = ROOT / "results/rq5"
WORK = Path(os.environ.get("RQ5_WORK", ROOT / "work/rq5")).resolve()
