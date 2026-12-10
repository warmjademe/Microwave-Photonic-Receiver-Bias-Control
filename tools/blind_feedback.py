"""Compare two label-free 16-probe bias sweeps on independent payload frames."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source-code/our-method"))
from protocol import ACTION, BITS, DEST, blocks, budget_step, obs

PROBE_SEED = 9287143
SIGNALS = ("power", "scatter")


def capture_device(task):
    from simulator import g, state_info, state_objects

    device, records = task
    cache = {}
    readings = []
    for record in records:
        row = pd.Series(record)
        condition, seed = state_info(row, row)
        dev, chain = state_objects(device, int(row.rf_GHz), cache)
        thermal, _ = g.prepare(dev, condition[2], condition[1], condition[3], condition[4])
        snapshot, _, _ = g.state_after(chain, condition[1], thermal, ACTION, 0)
        for index, current in enumerate(ACTION):
            fields = {name: getattr(snapshot, name)[index:index + 1]
                      for name in ("k", "sigma", "rin", "incident_W", "dc_signal_A")}
            probe = replace(snapshot, **fields)
            bank = g.pilot.make_bank(chain.plant,
                                     [*seed, PROBE_SEED, int(row.horizon_s), int(current)], 5)
            spectrum = probe.waveform(condition[5], bank)[0]
            measured = g.R.raw_observation(chain.plant.sc, spectrum, row.rss_ref_dBm,
                                           row.rf_GHz, row.board_read_C,
                                           row.board_change_60s_K, current)
            readings.append((row.window_id, current, measured[-2], measured[-1]))
    return readings


def capture(split, workers, folder):
    design = pd.read_csv(DEST / split / "sampling_index.csv.gz", float_precision="round_trip")
    frame = obs(split).merge(design, on="window_id", validate="one_to_one")
    tasks = [(int(device), group.to_dict("records")) for device, group in frame.groupby("device_id")]
    with ProcessPoolExecutor(workers) as pool:
        rows = [row for readings in pool.map(capture_device, tasks) for row in readings]
    result = pd.DataFrame(rows, columns=["window_id", "current", *SIGNALS])
    assert len(result) == 16 * len(frame) and np.isfinite(result[list(SIGNALS)]).all().all()
    result.to_csv(folder / (split + "_probes.csv.gz"), index=False, compression={"method":"gzip","mtime":0})


def requests(folder, split):
    probes = pd.read_csv(folder / (split + "_probes.csv.gz"), float_precision="round_trip")
    frame = obs(split)
    for signal in SIGNALS:
        values = probes.pivot(index="window_id", columns="current", values=signal).loc[frame.window_id, ACTION]
        frame[signal] = (values.idxmin(axis=1) if signal == "scatter" else values.idxmax(axis=1)).to_numpy()
    return frame


def decide(folder):
    means = requests(folder, "validation").groupby("horizon_s")[list(SIGNALS)].mean()
    frame = requests(folder, "test")
    decisions = frame[["window_id", "device_id"]].copy()
    for signal in SIGNALS:
        chosen = np.zeros(len(frame), dtype=int)
        for indices in blocks(frame):
            left = 36 * len(indices)
            for offset, index in enumerate(indices):
                row = frame.iloc[index]
                chosen[index] = budget_step(row[signal], means.at[row.horizon_s, signal],
                                            left, len(indices) - offset)
                left -= chosen[index]
            assert left == 0
        decisions[signal] = chosen
    decisions.to_csv(folder / "decisions.csv", index=False)
    means.to_csv(folder / "validation_means.csv")
    digest = hashlib.sha256((folder / "decisions.csv").read_bytes()).hexdigest()
    (folder / "decision.sha256").write_text(digest + "\n")


def score(folder):
    path = folder / "decisions.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (folder / "decision.sha256").read_text().strip()
    choices = pd.read_csv(path).set_index("window_id")
    records = []
    for file in sorted((ROOT / "results/rq5/counterfactual/windows").glob("*.npz")):
        with np.load(file) as z:
            for signal in SIGNALS:
                ids = z["ids"]
                current = choices.loc[ids, signal].to_numpy()
                for rep in range(3):
                    ix = np.arange(len(ids)), rep, current - 25
                    records.append(pd.DataFrame(dict(window_id=ids, method=signal, repeat=rep+1,
                                         current=current, errors=z["errors"][ix], sse=z["sse"][ix])))
    data = pd.concat(records, ignore_index=True)
    assert len(data) == len(choices)*len(SIGNALS)*3 and not data.duplicated(["window_id","method","repeat"]).any()
    data.to_csv(folder / "paired.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    metrics = {}
    for name, group in data.groupby("method"):
        mse = group.sse.sum() / (len(group) * 24000)
        metrics[name] = dict(errors=int(group.errors.sum()), bits=len(group)*BITS,
                             ber_pct=100*group.errors.sum()/(len(group)*BITS),
                             evm_pct=100*np.sqrt(mse), snr_db=-10*np.log10(mse))
    (folder / "summary.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["capture-validation", "capture-test", "decide", "score"])
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--output", type=Path, default=ROOT / "work/blind_feedback")
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage.startswith("capture-"):
        capture(args.stage.split("-")[1], args.workers, args.output)
    elif args.stage == "decide":
        decide(args.output)
    else:
        score(args.output)
