"""Recompute coverage on the pre-supplement grid from paired bit-error counts."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HOLDS = (60, 120, 300, 600)
BITS_PER_BATCH = 3980


def audit():
    total = np.zeros(4, dtype=np.int64)
    seen = set()
    for split in ("train", "validation", "test"):
        counts = np.zeros(4, dtype=np.int64)  # states, no passing action, mixed, all pass
        for path in sorted((ROOT / "data/fixed_grid" / split).glob("*.npz")):
            with np.load(path, allow_pickle=False) as data:
                device = int(data["device"])
                assert device not in seen and str(device) == path.stem
                seen.add(device)
                raw = data["counts"]
                times = data["times"].tolist()
                assert raw.shape == (len(data["ids"]), len(times), 4, 16)
                assert raw.dtype == np.uint16 and raw.max() <= BITS_PER_BATCH
                counts[0] += len(raw)
                for hold in HOLDS:
                    indices = [times.index(t) for t in (hold // 6, hold // 2, 5 * hold // 6)]
                    errors = raw[:, indices].sum(axis=(1, 2), dtype=np.int64)
                    n_pass = (20 * errors <= 12 * BITS_PER_BATCH).sum(axis=1)
                    counts[1:] += ((n_pass == 0).sum(), ((n_pass > 0) & (n_pass < 16)).sum(), (n_pass == 16).sum())
        total += counts
        print(split, dict(zip(("states", "none", "mixed", "all"), counts.tolist())))
    assert len(seen) == 200 and total.tolist() == [10400, 22665, 3855, 15080]
    print(f"Fixed grid: {total[2] + total[3]} feasible windows out of {sum(total[1:])}.")


if __name__ == "__main__":
    audit()
