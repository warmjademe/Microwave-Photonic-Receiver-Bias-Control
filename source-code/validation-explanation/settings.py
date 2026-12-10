"""Inputs for post-freeze decision replay on Kemei or in the public release."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("BOLT_EXPLAIN_OUT", HERE))
OUT.mkdir(parents=True, exist_ok=True)
if os.environ.get("BOLT_ADAPTER") == "kemei":
    from study import FIELDS, obs, blocks
    from joint_models import ART
    FOREST = ART / "extra16.joblib"
else:
    root = Path(os.environ["BOLT_RELEASE"]).resolve()
    sys.path.insert(0, str(root / "source-code/our-method"))
    from protocol import FIELDS, obs, blocks
    FOREST = root / "models/extra16.joblib"
from deployed_joint import BiasController
from joint_models import allocate, anchor_curve, pred, public_features

FREEZE = Path(os.environ["BOLT_FREEZE"]).resolve()
CONF = json.loads((FREEZE / "frozen.json").read_text())
SPEC = CONF["settings"]
assert CONF["group"] == "bandwidth_by_duration"
assert set(s["curve"] for s in SPEC.values()) <= {"bolt", "blend"}
assert hashlib.sha256(FOREST.read_bytes()).hexdigest() == CONF["assets"]["extra16.joblib"]
MODEL = BiasController(SPEC, FOREST)
FRAME = obs("test")
X = FRAME[list(FIELDS)].to_numpy(float)
with np.load(FREEZE / "prediction_curves.npz", allow_pickle=False) as z:
    np.testing.assert_array_equal(z["ids"], FRAME.window_id.to_numpy(str))
    CURVES = z["selected"]
ACTIONS = pd.read_csv(FREEZE / "actions.csv").set_index("window_id").loc[FRAME.window_id, "BOLT"].to_numpy(int)
BLOCKS = list(blocks(FRAME))

def predict(rows):
    m = MODEL.bolt
    q = np.stack([.5*pred(r, m.grid, m.floor, *m.model)
        + .5*anchor_curve(r, m.grid, m.floor/m.amplifier, *m.anchor) for r in rows])
    keys = 2 * (rows[:,7].astype(int) + 1) + (rows[:,8]>120)
    blend = np.array([SPEC[str(key)]["curve"] == "blend" for key in keys])
    if blend.any():
        q[blend] = .75*q[blend] + .25*MODEL.forest.predict(public_features(rows[blend]))
    return q

def score_cube():
    names, arrays = [], []
    for path in sorted(Path(os.environ["BOLT_COUNTERFACTUAL"]).glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            names.extend(z["ids"].astype(str))
            arrays.append(z["errors"])
    ix = pd.Index(names)
    assert ix.is_unique and set(ix) == set(FRAME.window_id)
    out = np.concatenate(arrays)[ix.get_indexer(FRAME.window_id)].astype("int64")
    assert out.shape == (1250, 3, 16) and out.min() >= 0
    return out
