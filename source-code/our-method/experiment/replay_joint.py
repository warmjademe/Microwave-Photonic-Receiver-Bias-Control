"""Replay original test traffic, now the joint selection and reporting set."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
from study import ACTION, DEST, PREVIOUS_OUT, g, state_info, state_objects, mids, errors, obs, blocks, constrained_bound

OUT = PREVIOUS_OUT / 'joint_selection'
BANK = OUT / 'paired_actions'
BANK.mkdir(parents=True, exist_ok=True)
NAMESPACES = (76192317, 19034531)


def replay(task):
    device, rows = task
    path = BANK / f'{device}.npz'
    ids = [row.window_id for row, _ in rows]
    if path.exists():
        with np.load(path) as saved:
            np.testing.assert_array_equal(saved['ids'], ids)
        return len(ids)
    cache = {}
    counts = np.zeros((len(rows), 2, len(ACTION)), np.int32)
    for ix, (row, design) in enumerate(rows):
        cond, seed = state_info(row, design)
        dev, chain = state_objects(device, int(row.rf_GHz), cache)
        temps, _ = g.prepare(dev, cond[2], cond[1], cond[3], cond[4])
        for sec in mids(int(row.horizon_s)):
            snap, _, _ = g.state_after(chain, cond[1], temps, ACTION, sec)
            for j, ns in enumerate(NAMESPACES):
                for b in range(g.BATCHES):
                    bank = g.pilot.make_bank(chain.plant, [*seed, ns, sec, b], 10)
                    wave = snap.waveform(cond[5], bank)
                    counts[ix,j] += g.pilot.demo.errors(chain.plant.sc, wave, bank[0][0])
    assert counts.min() >= 0 and counts.max() <= 47760
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, ids=np.array(ids), counts=counts)
    tmp.replace(path)
    return len(ids)


def full_cube(frame):
    shards = [np.load(p) for p in sorted(BANK.glob('*.npz'))]
    try:
        ids = pd.Index(np.concatenate([s['ids'] for s in shards]))
        assert ids.is_unique and set(ids) == set(frame.window_id)
        extra = np.concatenate([s['counts'] for s in shards])[ids.get_indexer(frame.window_id)]
    finally:
        for shard in shards: shard.close()
    return np.concatenate([errors('test',frame.window_id)[:,None,:], extra], axis=1)


def main():
    frame = obs('test')
    design = pd.read_csv(DEST/'test/sampling_index.csv.gz',float_precision='round_trip').set_index('window_id')
    tasks = [(int(d), [(r, design.loc[r.window_id]) for r in sub.itertuples(index=False)]) for d,sub in frame.groupby('device_id')]
    # namedtuple classes produced by DataFrame are not process-picklable
    from types import SimpleNamespace
    tasks = [(d,[(SimpleNamespace(**r._asdict()),s) for r,s in rows]) for d,rows in tasks]
    with ProcessPoolExecutor(14) as pool:
        for i,future in enumerate(as_completed([pool.submit(replay,t) for t in tasks]),1):
            print('receiver',i,'/',len(tasks),'windows',future.result(),flush=True)
    cube=full_cube(frame); ix=pd.Index(frame.window_id)
    checks=0
    for folder in [OUT/'selection_inputs/business',PREVIOUS_OUT/'baselines_first/rq4_cpu_three_runs/baseline_business_repeats']:
        for p in sorted(folder.glob('*.csv.gz')):
            a=pd.read_csv(p)
            np.testing.assert_array_equal(cube[ix.get_indexer(a.window_id),a['repeat']-1,a.mA-25],a.errors)
            checks+=len(a)
    pooled=cube.sum(axis=1)
    best=constrained_bound(pooled,frame)
    result=dict(rows_cross_checked=checks, windows=len(frame),bits=int(len(frame)*3*47760),errors_with_hindsight=best,
                oracle_relative_reduction=100*(1-best/2185370),source_namespaces=[3,*NAMESPACES])
    assert checks==67500
    (OUT/'oracle.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)

if __name__=='__main__': main()
