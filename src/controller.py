"""Fit the two bias-control components on training devices and evaluate the selected current."""
import argparse
import csv
import gzip
from pathlib import Path
import numpy as np
from adaptive_correction import AdaptiveCorrection
from control_data import Local, centered, folds
from curve_models import fit_a

FIELDS = ("rf_GHz", "board_read_C", "board_change_60s_K", "current_mA",
          "rss_ref_dBm", "combined_W", "scatter", "width_GHz")
ACTIONS = np.arange(25, 41)
BITS = 47760
SEED = 2601208


def read_inputs(folder):
    keys, inputs, devices = [], [], []
    with (folder / "observations.csv").open() as stream:
        for row in csv.DictReader(stream):
            holds = [int(row["horizon_s"])] if "horizon_s" in row else [120, 600]
            for hold in holds:
                keys.append((row["state_id"], hold))
                inputs.append([float(row[field]) for field in FIELDS] + [hold])
                devices.append(int(row["device_id"]))
    x = np.asarray(inputs)
    assert len(keys) == len(set(keys)) and np.isfinite(x).all() and (x[:, 5] > 0).all()
    x[:, 5] = 10 * np.log10(x[:, 5])  # watts to dBW, as used for learning
    return keys, x, np.array(devices)


def read_counts(folder, keys):
    index = {key: i for i, key in enumerate(keys)}
    counts = np.full((len(keys), 16), -1, dtype=np.int32)
    with gzip.open(folder / "actions.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            i = index[row["state_id"], int(row["horizon_s"])]
            j = int(row["candidate_mA"]) - 25
            assert 0 <= j < 16 and counts[i, j] == -1 and int(row["bits"]) == BITS
            errors = int(row["errors"])
            assert errors == int(row["err_half1"]) + int(row["err_half2"])
            counts[i, j] = errors
    assert ((counts >= 0) & (counts <= BITS)).all()
    return counts


def fit_pair(x, y, devices):
    fold = folds(x, devices, 3, SEED + 1)
    oof = np.empty_like(y)
    for j in range(3):
        train = fold != j
        predictor = fit_a("transformer", x[train], y[train], SEED + j)
        oof[~train] = predictor(x[~train])
    primary = fit_a("transformer", x, y, SEED + 3)
    return primary, Local(x, centered(y) - oof, full=True, neighbors=24)


def train(x, counts, devices):
    y = counts * (100. / BITS)
    held = folds(x, devices, 5, SEED) == 0
    prior, residual = fit_pair(x[~held], y[~held], devices[~held])
    gate = AdaptiveCorrection(x[held], prior(x[held]), residual(x[held]), y[held])
    primary, local = fit_pair(x, y, devices)
    return primary, local, gate


def choose(model, x):
    primary, local, gate = model
    return ACTIONS[(primary(x) + gate(x, local(x))).argmin(axis=1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()
    keys, x, devices = read_inputs(args.dataset / "train")
    candidates = read_counts(args.dataset / "train", keys)
    model = train(x, candidates, devices)
    keys, x, evaluation_devices = read_inputs(args.dataset / args.split)
    assert set(devices).isdisjoint(evaluation_devices)
    actions = choose(model, x)
    counts = read_counts(args.dataset / args.split, keys)
    errors = counts[np.arange(len(actions)), actions - 25].sum()
    print(f"{args.split}: {errors} errors / {len(actions) * BITS} bits; "
          f"BER {100 * errors / (len(actions) * BITS):.4f}%, mean bias {actions.mean():.4f} mA")


if __name__ == "__main__":
    main()
