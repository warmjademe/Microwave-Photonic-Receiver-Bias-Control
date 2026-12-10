"""Check shared trial conditions and compare continuous and matched-thermal-reset histories."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main(folder):
    paths = (folder, folder/"common36")
    keys = ["device", "hold_s", "window", "policy"]
    inputs = ["width_GHz","carrier_GHz","offset_nm","plate_start_C","plate_end_C","input_dBm",
              "board_read_C","board_change_60s_K","rss_ref_dBm","bits"]
    tables = [pd.read_csv(p/"windows.csv.gz",float_precision="round_trip") for p in paths]
    np.testing.assert_array_equal(tables[0][keys+inputs], tables[1][keys+inputs])
    for i,t in enumerate(tables):
        assert t.groupby(["device","hold_s","policy"]).selected_mA.sum().eq(36*8).all()
        with np.load(paths[i]/"thermal_state.npz") as z:
            indices = t.index[t.policy.eq("Fixed36")]
            ref = z["states"][indices]
            if i == 0:
                fixed_states = ref
            else:
                np.testing.assert_array_equal(ref,fixed_states)
    fixed = tables[0].policy.eq("Fixed36")
    np.testing.assert_array_equal(tables[0][fixed].to_numpy(),tables[1][fixed].to_numpy())
    frames = []
    for name,t in zip(("continuous","common36"),tables):
        s = t.pivot(index=keys[:3],columns="policy",values="errors")
        s["thermalnet_minus_bolt"] = s.ThermalNet-s.BOLT
        frames.append(s.add_prefix(name+"_"))
    windows = pd.concat(frames,axis=1)
    dev = windows.groupby(level=0).sum()
    absolute = dev.continuous_thermalnet_minus_bolt-dev.common36_thermalnet_minus_bolt
    per_device_bits = tables[0].loc[fixed].groupby("device").bits.sum().to_numpy()
    samples = np.random.default_rng(71422803).integers(len(dev),size=(20000,len(dev)))
    delta = 100*absolute.to_numpy()[samples].sum(1)/per_device_bits[samples].sum(1)
    summary = dict(continuous_fewer_bits=int(dev.continuous_thermalnet_minus_bolt.sum()),
        common36_fewer_bits=int(dev.common36_thermalnet_minus_bolt.sum()),
        change_in_fewer_bits=int(absolute.sum()),
        change_in_ber_advantage_percentage_points=100*absolute.sum()/per_device_bits.sum(),
        paired_bootstrap_95_pp=np.percentile(delta,[2.5,97.5]).tolist(),
        equal_fixed36_waveform_features_errors_and_state_rows=int(fixed.sum()),
        rows_with_changed_decisions={str(m):int((tables[0].selected_mA[mask]!=tables[1].selected_mA[mask]).sum())
            for m in tables[0].policy.unique() for mask in [tables[0].policy.eq(m)]})
    (folder/"comparison.json").write_text(json.dumps(summary,indent=2)+"\n")
    windows.to_csv(folder/"paired_errors.csv.gz")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    main(parser.parse_args().folder)
