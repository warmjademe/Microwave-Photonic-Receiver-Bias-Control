"""Recount the paper's matched-current validation result and the independent physical comparison."""
from pathlib import Path
import csv
import gzip
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]


def matched_validation():
    with (ROOT / "results/matched_validation_choices.csv").open() as stream:
        choices = {(r["state_id"], r["horizon_s"]):
                   (int(r["controller_mA"]), int(r["lookup_mA"])) for r in csv.DictReader(stream)}
    totals = [Counter(), Counter()]
    with gzip.open(ROOT / "data/two_holds/validation/actions.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            current = int(row["candidate_mA"])
            for totals_i, chosen in zip(totals, choices[row["state_id"], row["horizon_s"]]):
                if current == chosen:
                    totals_i.update(errors=int(row["errors"]), bits=int(row["bits"]), windows=1, current=current)
    for name, s in zip(("controller", "lookup"), totals):
        assert s["windows"] == len(choices) == 1400
        percent = 100 * s["errors"] / s["bits"]
        print(f"{name}: {s['errors']} / {s['bits']} bits = {percent:.4f}%, {s['current'] / s['windows']:.4f} mA")
    return totals


def thermal_reversal():
    devices = defaultdict(dict)
    with (ROOT / "results/per_device_counts.csv").open() as stream:
        for row in csv.DictReader(stream):
            if tuple(row[k] for k in ("rf", "width", "dbm", "seconds")) == ("16", "50", "-95", "600"):
                devices[row["dev"]][int(row["temp"])] = int(row["errors40"]) - int(row["errors32"])
    reversals = sum(errors[25] < 0 < errors[29] for errors in devices.values())
    assert reversals == len(devices) == 15
    print(f"Independent mechanism study: {reversals}/{len(devices)} devices reverse the 40 vs 32 mA ranking.")


if __name__ == "__main__":
    matched_validation()
    thermal_reversal()
