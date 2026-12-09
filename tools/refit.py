"""Refit final response models and budget correction using training devices only."""
import os,sys,argparse,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"source-code/our-method"))
import numpy as np
import pandas as pd
from protocol import ROOT,FIELDS,BITS,obs,errors
from fit_response import batch,train,anchor_model,augment,curve_target,hist_arrays
import fit_budget
from joint_models import public_features
from sklearn.ensemble import ExtraTreesRegressor
import joblib

def main(folder):
    folder.mkdir(parents=True,exist_ok=False)
    for item in ["boost_physics.npz","extra.npz","joint_freeze.json"]:
        shutil.copyfile(ROOT/"models"/item,folder/item)
    f=obs("train")
    x=f[list(FIELDS)].to_numpy(float)
    y=errors("train",f.window_id)
    with np.load(folder/"boost_physics.npz") as archive:
        grid,floor=archive["grid"],archive["floor"]
    z,prior=batch(x,grid,floor)
    _,model=train(z,y,prior,1,31)
    np.savez_compressed(folder/"boost_weights.npz",**model)
    corrected=floor/(10**.2)
    z,prior=batch(x,grid,corrected)
    previous=x.copy()
    previous[:,-1]=1e-5
    before,_=batch(previous,grid,corrected)
    start=before[np.arange(len(f)),x[:,3].astype(int)-25].copy()
    start[:,16]=x[:,2]
    with np.load(ROOT/"data/training_aux/training_state.npz") as a:
        ix=pd.Index(a["ids"]).get_indexer(f.window_id)
        assert np.all(ix>=0) and len(set(ix))==len(f)
        truth=a["pre"][ix]
    cross,_,pre=anchor_model(f,truth,start,start[:1])
    features,prob=augment(z,start,cross)
    m=curve_target(f,features,prob,y,"physical")
    trees=[hist_arrays(tree) for tree in (*pre,m)]
    np.savez_compressed(folder/"response_trees.npz",mix=.5,use_anchor=True,**{f"tree_{i}_{j}":v for i,tree in enumerate(trees) for j,v in enumerate(tree)})
    T=np.zeros((16,18,271))
    for (width,horizon),bank in fit_budget.tables(f,100.*y/BITS).items():
        band=(0,50,75,100).index(width)*4+(60,120,300,600).index(horizon)
        for j,v in enumerate(bank): T[band,j,:len(v)]=v
    np.savez_compressed(folder/"table.npz",table=T,w1=np.empty((0,8)),b1=np.zeros(8),w2=np.empty((0,0)),b2=np.zeros(1))
    with np.load(ROOT/"data/training_aux/boost_training_curves.npz") as a:
        if "ids" in a: np.testing.assert_array_equal(a["ids"],f.window_id)
        curves=a["curves"]
        assert curves.shape==(len(f),16)
    fit_budget.torch.set_num_threads(1)
    fit=fit_budget.fit(f,curves,y,fit_budget.make_table(f,y),False)
    np.savez_compressed(folder/"poly_price.npz",coef=fit.coef.detach().numpy(),quad=False)
    with np.load(ROOT/"data/training_aux/training_business.npz") as extra:
        index = pd.Index(extra["ids"]).get_indexer(f.window_id)
        assert np.all(index >= 0) and len(np.unique(index)) == len(f)
        label = (y.astype(float) + extra["counts"][index].sum(axis=1)) / 3 * 100 / BITS
    forest = ExtraTreesRegressor(n_estimators=150, min_samples_leaf=16, max_features=1., random_state=192, n_jobs=5)
    forest.fit(public_features(x), label - label[:, 11:12])
    joblib.dump(forest, folder/"extra16.joblib", compress=2)
    print("Saved refitted models to",folder)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)
