"""Explain frozen 40-minus-32 mA cost predictions against two disjoint training backgrounds."""
from concurrent.futures import ProcessPoolExecutor
from math import comb
import multiprocessing as mp
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from settings import CURVES, FIELDS, FRAME as TEST, OUT, X as X_TEST, obs, predict, score_cube

GROUPS = {"carrier": (0,), "thermal": (1, 2), "current": (3,), "input_power": (4,), "waveform": (5, 6)}
SEED = 61052
N_GROUPS = len(GROUPS)
FULL = 2**N_GROUPS-1
TRAIN = obs("train")
X_TRAIN = TRAIN[list(FIELDS)].to_numpy(float)

def contrast(rows):
    q = predict(rows)
    return q[:,15]-q[:,7]

def explain(values):
    phi = np.zeros((len(values), N_GROUPS))
    for g in range(N_GROUPS):
        bit = 1 << g
        for mask in range(FULL):
            if not mask & bit:
                phi[:, g] += ((values[:, mask | bit] - values[:, mask])
                              / (N_GROUPS * comb(N_GROUPS-1, mask.bit_count())))
    residual = abs(phi.sum(1) + values[:, 0] - values[:, FULL])
    np.testing.assert_allclose(residual, 0, atol=1e-10)
    return phi, residual


def paired_game(x, donors, factual):
    """Exact coalition average over the specified finite interventional background."""
    n, k = len(x), len(donors)
    values = np.empty((n, FULL+1))
    values[:, 0] = contrast(donors).mean()
    values[:, FULL] = factual
    for mask in range(1, FULL):
        cols = [c for g, fields in enumerate(GROUPS.values()) if mask & (1 << g) for c in fields]
        hybrid = np.broadcast_to(donors, (n, k, 9)).copy()
        hybrid[:, :, cols] = x[:, None, cols]
        values[:, mask] = contrast(hybrid.reshape(-1, 9)).reshape(n, k).mean(1)
    return values


def conditional_game(x, train, factual, train_predictions):
    """kNN estimate of an observational coalition value. All scores use observed rows."""
    n = len(x)
    values = np.empty((n, FULL+1))
    values[:, 0] = train_predictions.mean()
    values[:, FULL] = factual
    # Empirical mid-ranks based on the training reference, including ties.
    ref_rank = np.empty_like(train)
    x_rank = np.empty_like(x)
    for j in range(7):
        ref = np.sort(train[:, j])
        for arr, ranks in [(x, x_rank), (train, ref_rank)]:
            ranks[:, j] = (ref.searchsorted(arr[:, j], 'left') +
                           ref.searchsorted(arr[:, j], 'right')) / (2*len(ref))
    distances = [cdist(x_rank[:, cols], ref_rank[:, cols], 'sqeuclidean') / len(cols)
                 for cols in GROUPS.values()]
    k = min(32, len(train))
    for mask in range(1, FULL):
        distance = sum(d for g, d in enumerate(distances) if mask & (1 << g))
        # Include all neighbors tied at the kth distance (especially for discrete carrier/current).
        radius = np.partition(distance, k-1, axis=1)[:, k-1]
        inside = distance <= radius[:, None] + 1e-14
        values[:, mask] = (inside @ train_predictions) / inside.sum(1)
    return values


def evaluate_stratum(key):
    width, hold = map(int, key)
    tr_index = TRAIN.groupby(["width_GHz", "horizon_s"]).indices[key]
    te_index = TEST.groupby(["width_GHz", "horizon_s"]).indices[key]
    x = X_TEST[te_index]
    source = TRAIN.iloc[tr_index]
    width_ids = np.sort(TRAIN.loc[TRAIN.width_GHz == width, "device_id"].unique())
    # Split devices once per width to keep A/B independent across holding times.
    perm = np.random.default_rng([SEED, width]).permutation(width_ids)
    factual = contrast(x)
    variants = {}
    donor_records = []
    for fold, pool in enumerate(np.array_split(perm, 2)):
        rng = np.random.default_rng([SEED, width, hold, fold])
        devices = np.intersect1d(pool, source.device_id.unique())
        selected = rng.choice(devices, min(8, len(devices)), replace=False)
        loc = [int(rng.choice(source.index[source.device_id == d])) for d in selected]
        variants["bank_" + str(fold+1)] = paired_game(x, X_TRAIN[loc], factual)
        donor_records.extend((width, hold, fold+1, int(TRAIN.device_id[i]), str(TRAIN.window_id[i]))
                             for i in loc)
    variants["both_banks"] = 0.5*(variants["bank_1"] + variants["bank_2"])
    variants["conditional_32"] = conditional_game(x, X_TRAIN[tr_index], factual,
                                                   contrast(X_TRAIN[tr_index]))
    frames = []
    for tag, values in variants.items():
        phi, residual = explain(values)
        frame = TEST.iloc[te_index][["window_id", "device_id", "width_GHz", "horizon_s"]].copy()
        frame["reference"] = tag
        frame["expected_gap_pp"] = values[:, 0]
        frame["predicted_gap_pp"] = factual
        for j, name in enumerate(GROUPS):
            frame["phi_" + name] = phi[:, j]
        frame["additivity_residual_pp"] = residual
        frames.append(frame)
    print("completed hardware width and dwell:", width, hold, "windows", len(x), flush=True)
    return pd.concat(frames), donor_records

def main():
    np.testing.assert_allclose(contrast(X_TEST), CURVES[:,15]-CURVES[:,7], atol=1e-10,rtol=0)
    keys = sorted(TEST.groupby(["width_GHz","horizon_s"]).indices)
    results = []
    with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("fork")) as pool:
        for records, _ in pool.map(evaluate_stratum, keys):
            results.append(records)
    attr = pd.concat(results)
    cube = score_cube()
    delta = cube[:,:,15]-cube[:,:,7]
    mag = 100*delta.sum(1)/(3*47760)
    truth = np.select([(delta>0).all(1) & (mag>=.1), (delta<0).all(1) & (mag<=-.1)],
                      ["32better","40better"],default="other")
    data = attr.merge(TEST[["window_id"]].assign(truth=truth),on="window_id",validate="many_to_one")
    data["pred"] = np.select([data.predicted_gap_pp>0, data.predicted_gap_pp<0],["32","40"],default="tie")
    cols=["phi_"+k for k in GROUPS]
    primary = data.query("reference=='both_banks'")
    primary.groupby(["truth","pred"]).size().rename("windows").to_csv(OUT/"direction.csv")
    summary = data.assign(**{k:abs(data[k]) for k in cols}).groupby(["reference","truth"])[cols].mean()
    summary.to_csv(OUT/"shapley_summary.csv")
    print(summary.to_string())
    primary.to_csv(OUT/"shapley_window.csv.gz",index=False)
if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
