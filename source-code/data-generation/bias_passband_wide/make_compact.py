"""Build a device-disjoint 200,000-action subset of the four-duration simulation."""
import csv
import gzip
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PARENT = ROOT / 'dataset' / 'bias_passband_200_wide16_50_v1'
TARGET = ROOT / 'dataset' / 'bias_passband_200_wide16_50_compact200k_v1'
WINDOWS = {'train': 10000, 'validation': 1250, 'test': 1250}
FILES = ['observations.csv', 'sampling_index.csv.gz', 'actions.csv.gz']
SEED = 20261209


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def filter_file(source, target, ids, expected):
    # Copy original field text (including floating point spelling) and row order.
    opener = gzip.open if source.suffix == '.gz' else open
    with opener(source, 'rt', newline='') as reader, target.open('wb') as stream:
        dest = gzip.GzipFile(filename='', fileobj=stream, mode='wb', mtime=0) if source.suffix == '.gz' else stream
        try:
            header = next(reader)
            assert next(csv.reader([header]))[0] == 'window_id'
            dest.write(header.encode())
            count = 0
            for line in reader:
                if line.split(',', 1)[0] in ids:
                    dest.write(line.encode())
                    count += 1
            assert count == expected
        finally:
            if dest is not stream:
                dest.close()


def make_split(split, count, out):
    src = PARENT / split
    obs = pd.read_csv(src / FILES[0])
    design = pd.read_csv(src / FILES[1])
    info = obs.merge(design, on='window_id', validate='one_to_one')
    actions = pd.read_csv(src / FILES[2])
    mat = actions.pivot(index='window_id', columns='candidate_mA', values='errors')
    assert list(mat) == list(range(25, 41)) and mat.notna().all().all()
    assert (actions.bits == 47760).all() and (actions.err_half1 + actions.err_half2 == actions.errors).all()
    assert set(mat.index) == set(info.window_id) and (mat.min(axis=1) <= 2388).all()
    zeros = mat.eq(0).sum(axis=1)
    info = info.set_index('window_id')
    pool = info.loc[zeros[zeros < 16].index].copy()
    # Use only design information for subsampling after the all-zero eligibility check.
    pool['tie'] = [hashlib.sha256(f'{SEED}:{split}:{w}'.encode()).hexdigest() for w in pool.index]
    pool['temp_band'] = np.floor((pool.target_plate_C - 16) / 4).astype(int)
    pool = pool.sort_values(['width_GHz','rf_GHz','horizon_s','device_id','temp_band',
                             'injected_dBm','target_plate_C','tie'], kind='stable')
    rng = np.random.default_rng([SEED, list(WINDOWS).index(split)])
    positions = np.floor((np.arange(count) + rng.random()) * len(pool) / count).astype(int)
    picked = pool.iloc[positions]
    ids = set(picked.index)
    assert len(ids) == count and set(picked.device_id) == set(info.device_id)
    assert set(picked.rf_GHz) == set(range(3, 17)) and set(picked.horizon_s) == {60,120,300,600}
    assert set(picked.width_GHz) == {0,50,75,100} and set(picked.target_plate_C).issuperset({16,50})
    assert set(picked.injected_dBm).issuperset({-95,-89})
    out.mkdir()
    for name in FILES:
        filter_file(src / name, out / name, ids, count * (16 if name == FILES[-1] else 1))
        old = pd.read_csv(src / name)
        new = pd.read_csv(out / name)
        pd.testing.assert_frame_equal(new, old[old.window_id.isin(ids)].reset_index(drop=True))
    audit = {
        'parent_windows': len(info), 'all_zero': int((zeros == 16).sum()),
        'exactly_12_zero': int((zeros == 12).sum()), '12_to_15_zero': int(zeros.between(12,15).sum()),
        'eligible': len(pool), 'not_sampled': len(pool)-count, 'kept': count, 'actions': count*16,
        'kept_12_to_15_zero': int(zeros.loc[picked.index].between(12,15).sum()),
        'devices': picked.device_id.nunique(), 'source_unique_states': picked.state_id.nunique(),
    }
    coverage = picked.groupby(['width_GHz','rf_GHz','horizon_s']).size().rename('kept').to_frame()
    coverage = pool.groupby(['width_GHz','rf_GHz','horizon_s']).size().rename('eligible').to_frame().join(coverage).fillna(0).astype(int)
    return audit, coverage.assign(split=split).reset_index(), set(picked.device_id)


def run():
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=PARENT,check=True)
    if TARGET.exists():
        existing = json.loads((TARGET/'selection.json').read_text())
        assert existing['parent_manifest_sha256'] == sha(PARENT/'SHA256SUMS')
        subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=TARGET,check=True)
        return
    tmp = Path(tempfile.mkdtemp(prefix='.compact200k-', dir=TARGET.parent))
    try:
        summary, coverage, devices = {}, [], set()
        for split, count in WINDOWS.items():
            report, by_group, cohort = make_split(split, count, tmp/split)
            assert devices.isdisjoint(cohort)
            devices.update(cohort)
            summary[split] = report
            coverage.append(by_group)
        assert len(devices) == 200 and sum(r['actions'] for r in summary.values()) == 200000
        pd.concat(coverage).to_csv(tmp/'coverage.csv', index=False)
        pd.DataFrame(summary).T.rename_axis('split').to_csv(tmp/'summary.csv')
        metadata = dict(parent=PARENT.name, parent_manifest_sha256=sha(PARENT/'SHA256SUMS'),
                        seed=SEED, split=summary, selector_sha256=sha(Path(__file__)))
        (tmp/'selection.json').write_text(json.dumps(metadata,indent=2)+'\n')
        (tmp/'README.md').write_text(
            '# 无导频偏置控制温漂仿真数据集（20 万条）\n\n'
            '每个窗口由工况和要求保持时长确定。25–40 mA 的 16 档电流共用相同业务，每档 47,760 比特。'
            '父库至少有一档 BER ≤5%。本版本再排除 16 档均观测到零错比特的窗口，保留其余窗口作为抽样总体。'
            '部分档零误码的窗口可参与抽样。入选后保留全部 16 档，观测、标签和噪声种子与父库对应记录相同。\n\n'
            '在原有设备互斥的训练、验证、测试划分内，按通带、载频、保持时长、设备、温度和输入功率排序，'
            '按固定随机起点等距抽样。三个划分分别保留 10,000、1,250、1,250 个窗口。'
            '每个划分仍覆盖 3–16 GHz、16–50°C 的两个端点和四种保持时长。\n\n'
            'BER 结果描述可调且至少一档曾出现误码的工况。本版测试设备沿用父库原测试设备。'
            '模拟参数与业务保持时长定义见同级父库 README。summary.csv 给出排除及抽样数量，'
            'coverage.csv 给出各工况分层的可选窗口数和入选窗口数，selection.json 记录源数据及代码哈希。\n')
        with (tmp/'SHA256SUMS').open('w') as out:
            for p in sorted(tmp.rglob('*')):
                if p.is_file() and p.name != 'SHA256SUMS':
                    out.write(f'{sha(p)}  {p.relative_to(tmp)}\n')
        subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=tmp,check=True)
        tmp.rename(TARGET)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


if __name__ == '__main__':
    run()

