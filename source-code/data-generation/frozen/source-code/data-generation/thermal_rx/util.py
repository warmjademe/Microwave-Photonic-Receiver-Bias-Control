from datetime import datetime, timezone
import json
import os
import platform
from pathlib import Path
import numpy as np

SOURCE = Path(__file__).resolve().parents[1]
PROJECT = SOURCE.parents[1]
DATASET = PROJECT/'dataset'


def require_host():
    if platform.node() != os.environ.get('MWP_LEGACY_HOST'):
        raise RuntimeError('Set MWP_LEGACY_HOST to the designated legacy computation host.')


def now():
    return datetime.now(timezone.utc).isoformat()


def _default(o):
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, np.generic): return o.item()
    if isinstance(o, Path): return str(o)
    raise TypeError(type(o))


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, default=_default)+'\n', encoding='utf-8')
    tmp.replace(path)


def load_spec(path=None):
    path = SOURCE/'parameters/spec_v2.json' if path is None else Path(path)
    spec = json.loads(path.read_text(encoding='utf-8'))
    fit = json.loads((SOURCE/spec['laser']['fit_file']).read_text(encoding='utf-8'))
    spec['laser'].update(t0_k=fit['adopted']['t0_k'], t1_k=fit['adopted']['t1_k'],
                         dlambda_nm_per_k=fit['adopted']['dlambda_nm_per_k'])
    fiber = json.loads((SOURCE/'parameters/fiber_v1.json').read_text(encoding='utf-8'))
    spec['fiber'].update(tcd_ps_per_km_k=fiber['adopted']['tcd_ps_per_km_k'],
                         group_index=fiber['adopted']['group_index'])
    return spec
