"""Positive control: reproduce the released BOLT actions using the same CPU refit as the masked model."""
import argparse, hashlib, json, os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd


def main(repository, work, output):
    work.mkdir(parents=True, exist_ok=False)
    env=os.environ.copy()
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS","MKL_NUM_THREADS"):
        env[name]="1"
    env["CUDA_VISIBLE_DEVICES"]=""
    def run(*args):
        subprocess.run([sys.executable,"-u",*map(str,args)],env=env,check=True)
    models=work/"models"
    choice=work/"selection"
    run(repository/"tools/refit.py",models)
    for step in ("fit","select","decide"):
        run(repository/"tools/validation_protocol.py",step,"--models",models,"--output",choice)
    def actions(path):
        return pd.read_csv(path).set_index("window_id").BOLT.sort_index()
    published=repository/"results/validation_protocol"
    a=actions(choice/"actions.csv")
    b=actions(published/"actions.csv")
    np.testing.assert_array_equal(a.index,b.index)
    np.testing.assert_array_equal(a,b)
    fresh=json.loads((choice/"frozen.json").read_text())
    old=json.loads((published/"frozen.json").read_text())
    assert old["group"]==fresh["group"] and old["settings"]==fresh["settings"]
    output.mkdir(parents=True,exist_ok=True)
    report=dict(test_windows_checked=len(a),different_current_choices=int((a!=b).sum()),identical_frozen_settings=True,
                result="Full-model refit reproduced all released full BOLT actions with observed waveforms.",
                public_decision_sha256=hashlib.sha256((published/"actions.csv").read_bytes()).hexdigest(),
                refitted_decision_sha256=hashlib.sha256((choice/"actions.csv").read_bytes()).hexdigest())
    (output/"full_refit_check.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("repo","work","output"):
        parser.add_argument("--"+arg,type=Path,required=True)
    args=parser.parse_args()
    main(args.repo.resolve(),args.work.resolve(),args.output.resolve())

