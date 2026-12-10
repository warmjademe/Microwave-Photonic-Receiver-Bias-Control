"""Matched retraining of BOLT without measured combined output power and constellation dispersion.

Usage: python paired_waveform.py --repo /path/to/release --work /new/work --output /path/to/result
Only pre-adjustment fields are masked. All 16 physical outcomes and training-only supervised targets are unchanged.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd


WAVE = ("combined_W", "scatter")
BITS = 47760
METHODS = ("full", "without_waveform")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, body):
    path.write_text(json.dumps(body, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def mask_observations(source, dest, medians):
    """Load only lawful columns, attach the two fixed training medians at the raw input."""
    headers = pd.read_csv(source, nrows=0).columns
    f = pd.read_csv(source, usecols=[k for k in headers if k not in WAVE], float_precision="round_trip")
    for k in WAVE:
        f[k] = medians[k]
    f[list(headers)].to_csv(dest, index=False)
    assert all(f[k].nunique() == 1 for k in WAVE)
    return f


def run(script, *args, env):
    subprocess.run([sys.executable, "-u", str(script), *map(str, args)], env=env, check=True)


def create_view(repo, work):
    work.mkdir(parents=True,exist_ok=False)
    (work/"source-code").mkdir()
    shutil.copytree(repo/"source-code/our-method", work/"source-code/our-method",ignore=shutil.ignore_patterns("__pycache__"))
    (work/"tools").mkdir()
    for file in ("refit.py","validation_protocol.py"):
        shutil.copyfile(repo/"tools"/file,work/"tools"/file)
    for name in ("models","data/training_aux","results/validation_protocol"):
        (work/name).mkdir(parents=True)
    # extra.npz implements the direct-regression comparator (never used by the full BOLT policy).
    for name in ("extra.npz","boost_physics.npz"):
        (work/"models"/name).symlink_to(repo/"models"/name)
    for name in ("training_state.npz","training_business.npz"):
        (work/"data/training_aux"/name).symlink_to(repo/"data/training_aux"/name)
    (work/"results/validation_protocol/protocol.json").symlink_to(repo/"results/validation_protocol/protocol.json")
    for split in ("train","validation","test"):
        (work/"data/compact200k"/split).mkdir(parents=True)
    full = pd.read_csv(repo/"data/compact200k/train/observations.csv",float_precision="round_trip")
    medians = {k:float(full[k].median()) for k in WAVE}
    train=work/"data/compact200k/train"
    mask_observations(repo/"data/compact200k/train/observations.csv",train/"observations.csv",medians)
    (train/"actions.csv.gz").symlink_to(repo/"data/compact200k/train/actions.csv.gz")
    dump(work/"mask.json",dict(training_windows=len(full),training_receivers=full.device_id.nunique(),raw_input_constants=medians))
    return medians


def rebuild_out_of_fold(work):
    """Follow the public crossfit recipe, recomputing every derived feature from the masked inputs."""
    sys.path.insert(0,str(work/"source-code/our-method"))
    from protocol import FIELDS,obs,errors
    from fit_response import batch,train
    f=obs("train")
    y=errors("train",f.window_id)
    # Identical device-level folds to tools/rebuild_aux.py.
    held_ids=[]
    rng=np.random.default_rng(2026120911)
    for _,part in f.groupby("width_GHz"):
        ids=rng.permutation(part.device_id.unique())
        held_ids.extend(ids[:max(1,round(len(ids)*.25))])
    held=f.device_id.isin(held_ids).to_numpy()
    ids=np.random.default_rng(7251).permutation(np.sort(f[~held].device_id.unique()))
    first=f.device_id.isin(ids[::2]).to_numpy()
    with np.load(work/"models/boost_physics.npz") as a:
        z,p=batch(f[list(FIELDS)].to_numpy(float),a["grid"],a["floor"])
    curves=np.full((len(f),16),np.nan)
    for training, scoring in ((~held,held),(first,~first&~held),(~first&~held,first)):
        assert set(f.device_id[training]).isdisjoint(f.device_id[scoring])
        model,_=train(z[training],y[training],p[training],1,31)
        scores=model.predict(z[scoring].reshape(-1,z.shape[-1])).reshape(scoring.sum(),16)
        scores+=np.log1p(400*p[scoring])
        costs=np.expm1(np.clip(scores,0,7))/4
        curves[scoring]=costs-costs[:,11:12]
    assert np.isfinite(curves).all()
    np.savez_compressed(work/"data/training_aux/boost_training_curves.npz",ids=f.window_id.to_numpy(str),curves=curves)
    print("Recomputed all 10,000 grouped out-of-fold curves using masked observations.",flush=True)


def paired_score(repo, work, output):
    out=work/"selection"
    decisions=pd.read_csv(out/"actions.csv").set_index("window_id").BOLT
    full=pd.read_csv(repo/"results/validation_protocol/actions.csv").set_index("window_id").BOLT
    settings={"full":full,"without_waveform":decisions}
    obs=pd.read_csv(work/"data/compact200k/test/observations.csv").set_index("window_id")
    assert set(decisions.index)==set(full.index)==set(obs.index)
    from protocol import blocks
    for series in settings.values():
        for block in blocks(obs.reset_index()):
            assert series.loc[obs.index[block]].sum()==36*len(block)
    frames=[]
    for path in sorted((repo/"results/rq5/counterfactual/windows").glob("*.npz")):
        with np.load(path,allow_pickle=False) as z:
            ix=np.arange(len(z["ids"]))
            for k,s in settings.items():
                amp=s.loc[z["ids"]].to_numpy()
                for r in range(3):
                    err=z["errors"][ix,r,amp-25]
                    sse=z["sse"][ix,r,amp-25]
                    assert (err>=0).all() and np.isfinite(sse).all()
                    frames.append(pd.DataFrame(dict(window_id=z["ids"],repeat=r+1,method=k,mA=amp,errors=err,sse=sse)))
    y=pd.concat(frames,ignore_index=True).join(obs[["device_id","width_GHz"]],on="window_id")
    assert len(y)==2*1250*3 and not y.duplicated(["window_id","repeat","method"]).any()
    def metrics(f):
        den=len(f)*BITS; ratio=f.sse.sum()/(len(f)*24000)
        return dict(errors=int(f.errors.sum()),bits=int(den),BER_pct=100*f.errors.sum()/den,EVM_pct=100*np.sqrt(ratio),SNR_db=-10*np.log10(ratio))
    pooled={k:metrics(v) for k,v in y.groupby("method")}
    archived=json.loads((repo/"results/validation_protocol/results.json").read_text())["method"]["BOLT"]["pooled"]
    assert pooled["full"]["errors"]==archived["errors"]
    np.testing.assert_allclose(pooled["full"]["EVM_pct"],archived["evm_pct"])
    by_dev=y.groupby(["device_id","width_GHz","method"]).errors.sum().unstack().reset_index()
    rng=np.random.default_rng(1279813)
    sampling=np.hstack([rng.choice(g.index,(10000,len(g))) for _,g in by_dev.groupby("width_GHz")])
    a=by_dev.without_waveform.to_numpy();b=by_dev.full.to_numpy()
    count=100*(1-b[sampling].sum(1)/a[sampling].sum(1))
    original_fit=json.loads((repo/"results/validation_protocol/frozen.json").read_text())
    masked_fit=json.loads((out/"frozen.json").read_text())
    report=dict(facts="Same simulator outcomes, original 13-baseline study; full vs train-refitted BOLT with both combined output power and constellation dispersion replaced at source by training constants. Reference-antenna input power is retained.",
                current_per_block_mA=36, scope="Retrospective comparison on the same previously studied 20 receivers and 1,250 windows.",
                masking=json.loads((work/"mask.json").read_text()), records=len(y), windows=1250, devices=20, payload_batches=3,
                frozen_groups={"full":original_fit["group"],"without_waveform":masked_fit["group"]},
                decision_hashes=dict(full=digest(repo/"results/validation_protocol/actions.csv"),without_waveform=digest(out/"actions.csv")),
                masked_frozen_sha256=digest(out/"frozen.json"),masked_oof_sha256=digest(work/"data/training_aux/boost_training_curves.npz"),
                errors_saved_by_measuring=int(a.sum()-b.sum()), relative_errors_saved_vs_without_pct=100*(1-b.sum()/a.sum()),
                interval95_device_bootstrap_pct=np.percentile(count,[2.5,97.5]).tolist(), device_wins_ties_losses=[int((b<a).sum()),int((b==a).sum()),int((b>a).sum())], windows_changed=int((decisions!=full.loc[decisions.index]).sum()),
                pooled=pooled,batches={str(r):{k:metrics(v) for k,v in g.groupby("method")} for r,g in y.groupby("repeat")})
    output.mkdir(exist_ok=True,parents=True)
    by_dev.to_csv(output/"device_counts.csv",index=False)
    pd.DataFrame(settings).loc[obs.index].to_csv(output/"actions.csv")
    y.to_csv(output/"paired_quality.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    shutil.copyfile(out/"frozen.json",output/"masked_freeze.json")
    dump(output/"summary.json",report)
    print(json.dumps(report,indent=2),flush=True)


def main(repo,work,output):
    env=os.environ.copy()
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"):
        env[name]="1"
        os.environ[name]="1"
    env["CUDA_VISIBLE_DEVICES"]=""
    if work.exists():
        raise ValueError("A new work directory is required to protect existing results.")
    medians=create_view(repo,work)
    rebuild_out_of_fold(work)
    run(work/"tools/refit.py",work/"refitted",env=env)
    selector=work/"tools/validation_protocol.py"
    args=("--models",work/"refitted","--output",work/"selection")
    run(selector,"fit",*args,env=env)
    val=work/"data/compact200k/validation"
    mask_observations(repo/"data/compact200k/validation/observations.csv",val/"observations.csv",medians)
    (val/"actions.csv.gz").symlink_to(repo/"data/compact200k/validation/actions.csv.gz")
    # Identify the masked edition and the two training/selection inputs before freezing.
    manifest=work/"data/compact200k/SHA256SUMS"
    manifest.write_text("".join(digest(work/file)+"  "+str(file)+"\n" for file in (Path("mask.json"),Path("data/compact200k/train/observations.csv"),Path("data/compact200k/validation/observations.csv"))))
    run(selector,"select",*args,env=env)
    test=work/"data/compact200k/test"
    mask_observations(repo/"data/compact200k/test/observations.csv",test/"observations.csv",medians)
    run(selector,"decide",*args,env=env)
    paired_score(repo,work,output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("repo","work","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    main(args.repo.resolve(),args.work.resolve(),args.output.resolve())

