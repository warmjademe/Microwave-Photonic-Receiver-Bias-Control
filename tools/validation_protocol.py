"""Reproduce the locked validation-selection audit with the historical BOLT simulator."""
import hashlib
import itertools
import json
import sys
import argparse
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
PUBLISHED = PROJECT/'results/validation_protocol'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('stage', choices=['fit','select','decide','score'])
parser.add_argument('--output',type=Path,default=PROJECT/'work/validation_protocol')
parser.add_argument('--models',type=Path,default=PROJECT/'models')
args=parser.parse_args()
STEP=args.stage
HERE=args.output.resolve()
if HERE == PUBLISHED or PUBLISHED in HERE.parents:
    raise SystemExit('Choose a work directory outside the distributed evidence.')
HERE.mkdir(exist_ok=True,parents=True)
os.environ['BOLT_MODELS']=str(args.models.resolve())
sys.path.insert(0,str(PROJECT/'source-code/our-method'))
PROTOCOL = json.loads((PUBLISHED / 'protocol.json').read_text())
READS = set()


def access_guard(event, args):
    if event != 'open' or not isinstance(args[0], (str, bytes)):
        return
    path = str(args[0])
    if path.startswith(str(PROJECT)+'/'):
        short=path[len(str(PROJECT))+1:]
        if short.startswith(('data/','results/','models/')):
            READS.add(short)
    if STEP in ('fit', 'select', 'decide'):
        blocked = ['/results/rq5/', '/results/test/', '/results/validation/',
                   '/results/validation_protocol/frozen.json', '/results/validation_protocol/results.json']
        if STEP != 'decide':
            blocked.append('/test/')
        else:
            blocked.extend(['/test/actions', '/test/sampling_index'])
        if STEP == 'fit':
            blocked.append('/validation/')
        if any(part in path for part in blocked):
            raise PermissionError(f'{STEP}: prohibited input {path}')


sys.addaudithook(access_guard)
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from protocol import BITS, FIELDS, DEST, blocks, errors, obs
from joint_models import ROOT, Candidate, arrays, public_features
from kernels import anchor_curve, forest_curve, pred
from allocate_blocks import allocate_blocks as actions_for


def ordered(f):
    order=list(blocks(f))
    return np.concatenate(order),np.cumsum([0]+[len(part) for part in order])


def train_labels(f):
    with np.load(PROJECT/'data/training_aux/training_business.npz') as aux:
        ids=pd.Index(aux['ids'])
        assert ids.is_unique and set(ids)==set(f.window_id)
        fresh=aux['counts'][ids.get_indexer(f.window_id)].sum(axis=1)
    return (errors('train',f.window_id).astype(float)+fresh)/3


def old_curves(x,m):
    first=np.stack([pred(row,m.grid,m.floor,*m.model) for row in x])
    anchor=np.stack([anchor_curve(row,m.grid,m.floor/m.amplifier,*m.anchor) for row in x])
    return .5*(first+anchor)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def files():
    paths = [ROOT / x for x in ('boost_weights.npz', 'boost_physics.npz', 'table.npz',
                                 'poly_price.npz', 'response_trees.npz', 'extra.npz')]
    paths += [ROOT / 'extra16.joblib', HERE / 'gain.joblib', PUBLISHED / 'protocol.json']
    return {p.name: sha(p) for p in paths}


def fit():
    f = obs('train')
    x = public_features(f[list(FIELDS)].to_numpy(float))
    y = train_labels(f) * 100 / BITS
    v = np.polynomial.legendre.legvander(np.linspace(-1, 1, 16), 6)
    targets = (y - y[:, 11:12]) @ np.linalg.pinv(v).T
    weights = 1 / np.maximum(.25, np.ptp(y, axis=1))**.45
    models = []
    for k in range(1, v.shape[1]):
        model = HistGradientBoostingRegressor(max_iter=175, max_leaf_nodes=24,
            min_samples_leaf=25, learning_rate=.07, early_stopping=False,
            l2_regularization=2, random_state=88)
        models.append(model.fit(x, targets[:, k], sample_weight=weights))
    joblib.dump(models, HERE / 'gain.joblib', compress=2)
    print('Gain training complete', len(f), f.device_id.nunique(), flush=True)


def curves_for(x, m):
    p = public_features(x)
    curve = old_curves(x, m)
    extra = joblib.load(ROOT / 'extra16.joblib')
    extra.n_jobs = 1
    models = joblib.load(HERE / 'gain.joblib')
    v = np.polynomial.legendre.legvander(np.linspace(-1, 1, 16), 6)
    gain = np.stack([g.predict(p) for g in models], axis=1) @ v[:, 1:].T
    return {'bolt': curve, 'blend': .75 * curve + .25 * extra.predict(p),
            'gain': gain - gain[:, 11:12]}


def groups(f):
    w = f.width_GHz.to_numpy(int)
    long = (f.horizon_s.to_numpy() > 120).astype(int)
    return {'global': np.zeros(len(f), int), 'bandwidth': w, 'duration': long,
            'narrow_by_duration': 2 * (w == 50) + long,
            'bandwidth_by_duration': 2 * (w + 1) + long}


def get_choices(x, curves, m, order, offsets, spec):
    return actions_for(x, curves[spec['curve']], order, offsets,
                       m.table * spec['continuation'], m.coef * spec['correction'])


def select():
    f = obs('validation')
    x = f[list(FIELDS)].to_numpy(float)
    y = errors('validation', f.window_id)
    m = Candidate(ROOT, 'anchor')
    order, offsets = ordered(f)
    c = curves_for(x, m)
    ix = np.arange(len(f))
    specs = [dict(curve=k, continuation=w, correction=v) for k, w, v in
             itertools.product(PROTOCOL['curves'], PROTOCOL['continuation'], PROTOCOL['correction'])]
    counts = []
    for spec in specs:
        a = get_choices(x, c, m, order, offsets, spec)
        counts.append(y[ix, a-25])
    counts = np.stack(counts)
    reports, audit = {}, []
    for name, key in groups(f).items():
        assert all(np.ptp(key[order[lo:hi]]) == 0 for lo, hi in zip(offsets, offsets[1:]))
        params, err = {}, 0
        for level in sorted(set(key)):
            use = key == level
            cost = counts[:, use].sum(1)
            for spec, error in zip(specs, cost):
                audit.append(dict(group=name,level=int(level),**spec,errors=int(error),
                                  windows=int(use.sum()),bits=int(use.sum())*BITS))
            winner = int(np.argmin(cost))
            params[str(level)] = specs[winner]
            err += int(cost[winner])
        reports[name] = dict(errors=err, parameters=params)
    win = min(PROTOCOL['groups'], key=lambda name: reports[name]['errors'])
    pd.DataFrame(audit).to_csv(HERE/'validation_candidate_scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    result = dict(group=win, settings=reports[win]['parameters'],
                  fallback=reports['global']['parameters']['0'], all_groups=reports,
                  assets=files(), dataset=sha(DEST/'SHA256SUMS'),
                  devices=sorted(map(int, set(f.device_id))), windows=len(f),
                  bits=len(f)*BITS, program=sha(__file__))
    write_json('frozen.json', result)
    print('FROZEN', win, reports[win], 'artifact SHA256', sha(HERE/'frozen.json'), flush=True)


def decide():
    freeze = json.loads((HERE/'frozen.json').read_text())
    assert freeze['assets'] == files() and freeze['dataset'] == sha(DEST/'SHA256SUMS')
    f = obs('test')
    assert set(f.device_id).isdisjoint(freeze['devices'])
    x = f[list(FIELDS)].to_numpy(float)
    m = Candidate(ROOT, 'anchor')
    c = curves_for(x, m)
    old = arrays(ROOT,'extra.npz','offsets children split threshold intercept coefficient mu sigma')
    c['direct'] = np.stack([forest_curve(row, *old) for row in x])
    order, offsets = ordered(f)
    groups_used = groups(f)[freeze['group']]
    result = pd.DataFrame({'window_id': f.window_id})
    for curve in ('direct', 'response'):
        for allocator in ('basic', 'conditioned'):
            chosen = np.zeros(len(f), int)
            for level in sorted(set(groups_used)):
                use = groups_used == level
                spec = dict(freeze['settings'].get(str(level), freeze['fallback']))
                if curve == 'direct':
                    spec['curve'] = 'direct'
                if allocator == 'basic':
                    spec.update(continuation=1., correction=0.)
                chosen[use] = get_choices(x, c, m, order, offsets, spec)[use]
            for lo, hi in zip(offsets, offsets[1:]):
                idx = order[lo:hi]
                assert np.ptp(groups_used[idx]) == 0 and chosen[idx].sum() == 36*len(idx)
            result[curve+'_'+allocator] = chosen
    result.rename(columns={'response_conditioned':'BOLT'}, inplace=True)
    selected=np.empty_like(c['bolt'])
    for key in sorted(set(groups_used)):
        use=groups_used==key
        spec=freeze['settings'].get(str(key),freeze['fallback'])
        selected[use]=c[spec['curve']][use]
    np.savez_compressed(HERE/'prediction_curves.npz',ids=f.window_id.to_numpy(str),
                        currents=np.arange(25,41),selected=selected,**c)
    result.to_csv(HERE/'actions.csv', index=False)
    write_json('decision_receipt.json', dict(freeze=sha(HERE/'frozen.json'),
               actions=sha(HERE/'actions.csv'), devices=sorted(map(int, set(f.device_id))), windows=len(f)))
    print('Frozen decisions recorded', len(f), flush=True)


def score():
    from validation_score import score_locked
    score_locked(HERE, PROJECT/'results', obs('test'), BITS, sha)


if __name__ == '__main__':
    {'fit': fit, 'select': select, 'decide': decide, 'score': score}[STEP]()
    write_json('access_'+STEP+'.json', sorted(READS))
