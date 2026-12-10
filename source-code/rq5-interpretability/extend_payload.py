"""Replay the three archived payload batches at every bias using the public waveform scorer."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from check_business import work
from paths import WORK, TEST_RESULTS
from protocol import ACTION, DEST, obs


def score_device(task):
    device, frame, design = task
    ids = frame.window_id.to_numpy(str)
    rows = [(r, design.loc[r.window_id], ACTION) for r in frame.itertuples(index=False)]
    result = work((device, rows, ACTION.tolist()))
    index = pd.MultiIndex.from_product([ids, range(1, 4), ACTION], names=['window_id','repeat','mA'])
    data = result.set_index(['window_id','repeat','mA']).loc[index]
    errors = data.errors.to_numpy(dtype=np.int32).reshape(len(ids), 3, 16)
    sse = data.sse.to_numpy().reshape(errors.shape)
    assert (errors >= 0).all() and np.isfinite(sse).all()
    with np.load(TEST_RESULTS / 'windows' / f'{device}.npz', allow_pickle=False) as ref:
        # Original scorer wrote one shard per device, with methods requesting a subset of currents.
        order = pd.Index(ids).get_indexer(ref['ids'])
        assert sorted(order.tolist()) == list(range(len(ids)))
        measured = ref['errors'] >= 0
        np.testing.assert_array_equal(errors[order][measured], ref['errors'][measured])
        np.testing.assert_allclose(sse[order][measured],ref['sse'][measured],rtol=1e-12,atol=1e-9)
    folder = WORK / 'counterfactual/windows'
    tmp = folder / f'{device}.tmp.npz'
    np.savez_compressed(tmp, ids=ids, errors=errors, sse=sse)
    tmp.replace(folder / f'{device}.npz')
    return int(measured.sum())


if __name__ == '__main__':
    import os
    (WORK / 'counterfactual/windows').mkdir(parents=True, exist_ok=True)
    data = obs('test')
    design = pd.read_csv(DEST/'test/sampling_index.csv.gz',float_precision='round_trip').set_index('window_id')
    tasks = [(int(d), group, design.loc[group.window_id]) for d,group in data.groupby('device_id')]
    with ProcessPoolExecutor(max_workers=min(12,len(os.sched_getaffinity(0)))) as pool:
        counts = list(pool.map(score_device,tasks))
    assert len(counts)==20 and sum(counts)==23739
    print('Verified 23,739 archived error counts and error energies; scored all 60,000 combinations.')
