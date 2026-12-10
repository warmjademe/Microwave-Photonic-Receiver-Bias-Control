"""Replay five hash-selected windows per receiver and recover individual frame counts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source-code/our-method"))
from protocol import DEST, obs
from simulator import g, state_info, state_objects, mids

CONFIG = ROOT / "results/validation_protocol"
NAMESPACES = json.loads((CONFIG / "protocol.json").read_text())["test_namespaces"]
BASELINE = "baseline_6_ThermalConditionedNetwork"


def replay_device(task):
    device, records = task
    cache = {}
    counts = []
    for record in records:
        row = pd.Series(record)
        cond, seed = state_info(row, row)
        dev, chain = state_objects(device, int(row.rf_GHz), cache)
        temperatures, _ = g.prepare(dev, cond[2], cond[1], cond[3], cond[4])
        currents = np.unique([row.BOLT, row[BASELINE]]).astype(int)
        for sec in mids(int(row.horizon_s)):
            snap, _, _ = g.state_after(chain, cond[1], temperatures, currents, sec)
            for repeat, namespace in enumerate(NAMESPACES, start=1):
                for batch in range(g.BATCHES):
                    bank = g.pilot.make_bank(chain.plant, [*seed, namespace, sec, batch], 10)
                    bits = bank[0][0]
                    payload = snap.waveform(cond[5], bank)
                    for current, waves in zip(currents, payload):
                        for start in (0, 5):
                            symbols = g.R.recover(chain.plant.sc, waves[start:start+5])
                            for offset in range(5):
                                index = start + offset
                                errors = g.R.error_count(symbols[offset:offset+1], bits[index:index+1])
                                counts.append((row.window_id, current, repeat, sec, batch, index, errors,
                                               bits.shape[1]))
    return counts


def run(folder, workers):
    frame = obs("test").merge(pd.read_csv(DEST / "test/sampling_index.csv.gz",
                            float_precision="round_trip"), on="window_id", validate="one_to_one")
    frame["rank"] = frame.window_id.map(lambda s: hashlib.sha256(("frame-audit-v1/" + s).encode()).hexdigest())
    frame = frame.sort_values("rank").groupby("device_id", sort=False).head(5)
    raw = pd.read_csv(CONFIG / "quality_window.csv.gz")
    raw = raw[raw.method.isin(["BOLT", BASELINE]) & raw.window_id.isin(frame.window_id)]
    acts = raw[raw.repeat.eq(1)].pivot(index="window_id", columns="method", values="mA")
    frame = frame.join(acts, on="window_id", validate="one_to_one")
    tasks = [(dev, group.to_dict("records")) for dev, group in frame.groupby("device_id")]
    with ProcessPoolExecutor(workers) as pool:
        counts = [item for group in pool.map(replay_device, tasks) for item in group]
    frames = pd.DataFrame(counts, columns=["window_id","mA","repeat","sec","batch","frame","frame_errors","frame_bits"])
    measured = raw.merge(frames, on=["window_id","mA","repeat"], validate="many_to_many")
    totals = measured.groupby(["window_id","repeat","method"]).frame_errors.sum()
    np.testing.assert_array_equal(totals,raw.set_index(["window_id","repeat","method"]).loc[totals.index, "errors"])
    assert len(measured) == 100 * 3 * 120 * 2
    frames.to_csv(folder / "frames.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    stats = {}
    for method, group in measured.groupby("method"):
        e = group.frame_errors
        worst = e.nlargest(len(e)//100)
        stats[method] = dict(windows=group.window_id.nunique(), frames=len(e), bit_errors=int(e.sum()),
                             frame_error_rate=float((e>0).mean()),
                             top_one_percent_share=float(worst.sum()/e.sum()))
    (folder / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--output", type=Path, default=ROOT/"work/frame_errors")
    args = cli.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    run(args.output, args.workers)
