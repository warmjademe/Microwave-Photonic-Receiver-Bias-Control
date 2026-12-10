"""Prospective continuous-state diagnostic on 20 entirely new virtual receivers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / x) for x in ("tools", "source-code/baselines", "source-code/our-method")]
import cpu_protocol as cpu
from controller import Controller
from simulator import DEVICE, g, mids

SEED = 71422801
FIRST_DEVICE = 920400
DEVICES = 20
WINDOWS = 8
HOLDS = (120, 600)
METHODS = ("BOLT", "ThermalNet", "Fixed36")


def device_design(index):
    # Paired 8 and 16 GHz within each bandwidth; same profile for both durations.
    widths = [50] * 10 + [75] * 4 + [100] * 4 + [0] * 2
    dev = FIRST_DEVICE + index
    assert dev not in DEVICE
    rng = np.random.default_rng([SEED, dev, 0])
    offset = rng.uniform(-.04, .04)
    phases = rng.uniform(0, 2 * np.pi, 2)
    phase = np.arange(WINDOWS + 1) * (2 * np.pi / WINDOWS)
    temperatures = 27 + 3 * np.sin(phase + phases[0])
    levels = -92 + 2 * np.sin(phase[:-1] + phases[1]) + rng.uniform(-.75, .75, WINDOWS)
    return dev, widths[index], (8, 16)[index % 2], offset, temperatures, levels


def propagate(device, state, start, rate, current, elapsed):
    junction, fiber, wdm = state
    return (g.advance(junction, start, rate, g.SLOPE * (current-25), elapsed, device["tau_laser_s"]),
            g.advance(fiber, start, rate, 0, elapsed, device["tau_fiber_s"]),
            g.advance(wdm, start, rate, 0, elapsed, 120.))


def snapshot(chain, state, plate, current):
    return g.state_after(chain, plate, state, np.array([current]), 0)[0]


def sensor_value(value, sensor, dev, hold, time):
    rng = np.random.default_rng([SEED, dev, hold, 1, int(time)+60])
    return sensor["lsb_k"] * np.rint((value + sensor["bias_k"] +
                                      rng.normal(0, sensor["noise_sd_k"])) / sensor["lsb_k"])


def read_waveform(chain, state, plate, current, dbm, carrier, temperature, change, observed):
    snap = snapshot(chain, state, plate, current)
    readings = []
    for bank, rss in observed:
        wave = snap.waveform(dbm, bank)[0]
        readings.append(g.R.raw_observation(chain.plant.sc, wave, rss, carrier, temperature, change, current))
    row = np.mean(readings, axis=0)
    assert np.isfinite(row).all() and row[5] > 0
    return row


def init_models(weights):
    global BOLT, NETWORK, CALIBRATION
    cpu.torch.set_num_threads(1)
    path = Path(weights).resolve()
    assert path.is_file()
    if path.suffix == ".pt":
        assert path.name == "nakai.pt" and path.parent.name == "models"
        cpu.BASE = path.parent.parent
        numeric = path.with_suffix(".not-numeric")
    else:
        numeric = path
    BOLT = Controller()
    NETWORK = cpu.direct(cpu.NUMBERED[5], 6, numeric_path=numeric)
    calibration = ROOT / "results/validation/validation_calibration.json"
    CALIBRATION = json.loads(calibration.read_text())["means"][cpu.NUMBERED[5]]


def simulate(task):
    index, history = task
    dev, width, carrier, offset, temperatures, levels = device_design(index)
    spec, d, _ = g.config(dev)
    chain = g.Chain(d, spec, carrier, width, np.full(64, offset))
    plant = chain.plant
    records, all_states = [], []
    for hold in HOLDS:
        initial = (np.full(64, temperatures[0] + 11*g.SLOPE), np.full(64, temperatures[0]), temperatures[0])
        states = {m: initial for m in METHODS}
        common_state = initial
        previous = dict.fromkeys(METHODS, 36)
        budgets = dict.fromkeys(METHODS, WINDOWS*36)
        sensor = d["sensors"]["laser_plate"]
        sensor_true = sensor_previous = temperatures[0]
        for j in range(WINDOWS):
            start, end = temperatures[j:j+2]
            rate = (end-start)/hold
            dbm = levels[j]
            now = sensor_value(sensor_true, sensor, dev, hold, j*hold)
            last = sensor_value(sensor_previous, sensor, dev, hold, j*hold-60)
            key = [SEED, dev, hold, j]
            obs = []
            for k in range(4):
                bank = g.pilot.make_bank(plant, [*key, 2, k], 5)
                _, coeff, antenna, _ = bank[0]
                ref = (np.sqrt(.001*10**(dbm/10))*plant.channel[0]*coeff +
                       np.sqrt(plant.noise_power)*antenna[:,0,:])
                rss = 10*np.log10(np.sum(abs(ref)**2, axis=-1).mean()/.001)
                obs.append((bank, rss))
            chosen, start_states, rows = {}, {}, {}
            for m in METHODS:
                start_states[m] = states[m] if history == "policy" else common_state
                row = np.r_[read_waveform(chain, start_states[m], start, previous[m], dbm, carrier, now, now-last, obs), width, hold]
                rows[m] = row
                count = WINDOWS-j
                if m == "BOLT":
                    action = int(BOLT.select(row, count-1, budgets[m]))
                elif m == "ThermalNet":
                    requested = int(NETWORK(cpu.model_input(row[None,:]))[0])
                    action = cpu.budget_step(requested, CALIBRATION[str(hold)], budgets[m], count)
                else:
                    action = 36
                assert 25 <= action <= 40
                budgets[m] -= action
                assert 25*(count-1) <= budgets[m] <= 40*(count-1)
                chosen[m] = action
            if j == 0:
                np.testing.assert_array_equal(rows["BOLT"], rows["ThermalNet"])
                np.testing.assert_array_equal(rows["BOLT"], rows["Fixed36"])
            del obs, bank
            errs = {m: [] for m in METHODS}
            bits = 0
            for elapsed in mids(hold):
                snaps = {}
                for m in METHODS:
                    state = propagate(d, start_states[m], start, rate, chosen[m], elapsed)
                    snaps[m] = snapshot(chain, state, start+rate*elapsed, chosen[m])
                for m in METHODS:
                    errs[m].append(0)
                for k in range(4):
                    bank = g.pilot.make_bank(plant, [*key, 3, elapsed, k], 10)
                    n = bank[0][0].size
                    bits += n
                    for m in METHODS:
                        wave = snaps[m].waveform(dbm, bank)
                        errors = int(g.pilot.demo.errors(plant.sc, wave, bank[0][0])[0])
                        assert np.isfinite(wave).all() and 0 <= errors <= n
                        errs[m][-1] += errors
            assert bits == 47760
            for m in METHODS:
                final = propagate(d, start_states[m], start, rate, chosen[m], hold)
                row = rows[m]
                records.append(dict(device=dev, hold_s=hold, window=j, policy=m, width_GHz=width,
                    carrier_GHz=carrier, offset_nm=offset, plate_start_C=start, plate_end_C=end, input_dBm=dbm,
                    board_read_C=row[1], board_change_60s_K=row[2], previous_mA=previous[m], rss_ref_dBm=row[4],
                    combined_W=row[5], scatter=row[6], selected_mA=chosen[m], budget_after=budgets[m],
                    errors_early=errs[m][0], errors_middle=errs[m][1], errors_late=errs[m][2],
                    errors=sum(errs[m]), bits=bits, mean_junction_start_C=np.mean(start_states[m][0]),
                    mean_junction_end_C=np.mean(final[0])))
                all_states.append(np.stack([np.r_[s[0], s[1], s[2]] for s in (start_states[m],final)]))
                states[m], previous[m] = final, chosen[m]
            common_state = propagate(d, common_state, start, rate, 36, hold)
            sensor_previous, sensor_true = [g.advance(sensor_true,start,rate,0.,t,sensor["lag_s"])
                                            for t in (hold-60,hold)]
        assert set(budgets.values()) == {0}
    return records, all_states


def summarize(data):
    device = data.groupby(["device","policy"]).agg({"errors":"sum","bits":"sum"}).unstack("policy")
    rng = np.random.default_rng(SEED+1)
    samples = rng.integers(len(device),size=(20000,len(device)))
    out = {"total_devices": len(device), "trajectory_pairs": len(data.groupby(["device","hold_s"])),
           "physical_windows_per_policy": len(data)//len(METHODS), "ber_percent": {},
           "comparisons": {}, "devices": device.errors.to_dict(orient="index")}
    for m in METHODS:
        out["ber_percent"][m] = 100*device.errors[m].sum()/device.bits[m].sum()
    paired = data.pivot(index=["device","hold_s","window"], columns="policy",values="errors")
    for m in METHODS[1:]:
        saved = device.errors[m]-device.errors.BOLT
        def counts(s):
            return dict(fewer=int((s>0).sum()), tied=int((s==0).sum()), more=int((s<0).sum()))
        diffs = paired[m]-paired.BOLT
        reduced = saved.to_numpy()[samples].sum(axis=1)
        denom = device.errors[m].to_numpy()[samples].sum(axis=1)
        out["comparisons"][m] = dict(fewer_errors=int(saved.sum()),
            relative_reduction_percent=float(100*saved.sum()/device.errors[m].sum()),
            paired_device_bootstrap_95_percent=np.percentile(100*reduced/denom,[2.5,97.5]).tolist(),
            device_directions=counts(saved), trajectory_directions=counts(diffs.groupby(level=[0,1]).sum()),
            window_directions=counts(diffs),
            per_hold_fewer_bits={str(k):int(v) for k,v in diffs.groupby(level=1).sum().items()})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--history", choices=("policy","common36"), default="policy",
                   help="Thermal state at each next decision: actual policy history or a common 36 mA history.")
    p.add_argument("--smoke", action="store_true", help="Only run the first device for infrastructure checks.")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    count = 1 if args.smoke else DEVICES
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_models, initargs=(args.weights,)) as pool:
        chunks = list(pool.map(simulate, [(i,args.history) for i in range(count)]))
    data = pd.DataFrame([r for rows,_ in chunks for r in rows])
    raw = np.asarray([s for _,states in chunks for s in states])
    assert raw.shape == (len(data), 2, 129)
    for _, group in data.groupby(["device","hold_s","policy"]):
        ordered = group.sort_values("window")
        assert ordered.selected_mA.sum() == 36*WINDOWS
        ix = ordered.index
        if args.history == "policy" or ordered.policy.iloc[0] == "Fixed36":
            np.testing.assert_array_equal(raw[ix[:-1],1], raw[ix[1:],0])
        np.testing.assert_array_equal(ordered.selected_mA.iloc[:-1], ordered.previous_mA.iloc[1:])
    data.to_csv(args.out/"windows.csv.gz", index=False)
    np.savez_compressed(args.out/"thermal_state.npz", states=raw)
    result = summarize(data)
    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if args.history == "common36":
        for _, group in data.groupby(["device","hold_s","window"]):
            np.testing.assert_array_equal(raw[group.index,0], np.repeat(raw[group.index[:1],0], len(METHODS), axis=0))
    result.update(seed=SEED, windows_per_trajectory=WINDOWS, holds_s=HOLDS, thermal_history=args.history,
        model_input_policy="waveform at each policy's previous applied current and the specified thermal state",
        sha256=dict(script=sha(__file__), baseline_weights=sha(args.weights),
                    freeze=sha(ROOT/"results/validation_protocol/frozen.json"),
                    calibration=sha(ROOT/"results/validation/validation_calibration.json")))
    (args.out/"summary.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("devices","sha256")}, indent=2))


if __name__ == "__main__":
    main()
