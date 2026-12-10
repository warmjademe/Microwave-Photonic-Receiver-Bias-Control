"""Reproduce the frozen passband and duration parameters using earlier payloads."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source-code/our-method"))
from joint_models import Candidate, ROOT as MODEL_DIR
from kernels import allocate
from protocol import FIELDS, ROOT, blocks, errors, obs


@njit
def allocate_blocks(x, curve, order, offsets, table, coef):
    action = np.empty(len(x), dtype=np.int64)
    for block in range(len(offsets) - 1):
        start, end = offsets[block:block + 2]
        remaining = 36 * (end - start)
        for pos in range(start, end):
            index = order[pos]
            chosen = allocate(x[index], curve[index], end-pos-1, remaining, table, coef, False)
            action[index] = chosen
            remaining -= chosen
        assert remaining == 0
    return action


def main():
    folder = ROOT / "results/selection"
    frame = obs("test")
    x = frame[list(FIELDS)].to_numpy(float)
    rows = np.arange(len(frame))
    groups = list(blocks(frame))
    order = np.concatenate(groups)
    offsets = np.cumsum([0] + list(map(len, groups)))
    with np.load(folder / "selection_business.npz") as archive:
        ids = pd.Index(archive["ids"])
        indices = ids.get_indexer(frame.window_id)
        assert ids.is_unique and len(ids) == len(frame) and np.all(indices >= 0)
        earlier = archive["counts"][indices].sum(axis=1) + errors("test", frame.window_id)
    with np.load(folder / "curves.npz") as archive:
        np.testing.assert_array_equal(archive["ids"], frame.window_id)
        curves = {"bolt": archive["bolt"], "blend": 0.75*archive["bolt"] + 0.25*archive["extra16"],
                  "gain": archive["gain"]}
    model = Candidate(MODEL_DIR, "anchor")
    specifications, choices, costs = [], [], []
    for curve_name, curve in curves.items():
        for beta in (0.2, 0.35, 0.55, 0.8, 1., 1.25, 1.55):
            for gamma in (0., 0.5, 1.):
                choice = allocate_blocks(x, curve, order, offsets, model.table*beta, model.coef*gamma)
                choices.append(choice)
                costs.append(earlier[rows, choice-25])
                specifications.append(dict(curve=curve_name, continuation=beta, correction=gamma))
    costs = np.array(costs)
    keys = 2*(1 + frame.width_GHz.to_numpy(int)) + (frame.horizon_s.to_numpy() > 120)
    expected = json.loads((MODEL_DIR / "historical/joint_freeze.json").read_text())["settings"]["bandwidth_and_duration"]
    action = np.empty(len(frame), dtype=int)
    for key in np.unique(keys):
        mask = keys == key
        best = np.argmin(costs[:, mask].sum(axis=1))
        assert specifications[best] == expected[str(key)]
        action[mask] = choices[best][mask]
    frozen = pd.read_csv(folder / "final_actions.csv.gz").set_index("window_id")
    np.testing.assert_array_equal(action, frozen.loc[frame.window_id, "bandwidth_and_duration"])
    print("Earlier payloads reproduce all eight regimes and all 1,250 frozen currents.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--historical"]:
        main()
    else:
        import subprocess
        for stage in ("fit", "select"):
            subprocess.run([sys.executable, str(Path(__file__).with_name("validation_protocol.py")),
                            stage, *sys.argv[1:]], check=True)
