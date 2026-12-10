"""Check select/freeze/test lineage and recompute the published validation-selected results."""
import json
import sys
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"source-code/our-method"))
from controller import Controller
from protocol import ROOT,FIELDS,BITS,blocks,obs
from validation_score import score_locked


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(papers=()):
    folder=ROOT/"results/validation_protocol"
    freeze=json.loads((folder/"frozen.json").read_text())
    training,validation,test=[obs(split) for split in ("train","validation","test")]
    receivers=[set(f.device_id) for f in (training,validation,test)]
    assert [len(g) for g in receivers]==[160,20,20]
    assert len(set.union(*receivers))==sum(map(len,receivers))
    assert set(freeze["devices"])==receivers[1]
    assert freeze["dataset"]==sha(ROOT/"data/compact200k/SHA256SUMS")
    assert freeze["program"]==sha(ROOT/"tools/validation_protocol.py")
    for asset,digest in freeze["assets"].items():
        path=folder/asset if asset in ("gain.joblib","protocol.json") else ROOT/"models"/asset
        assert sha(path)==digest,asset
    candidates=pd.read_csv(folder/"validation_candidate_scores.csv.gz")
    for (scheme,level), part in candidates.groupby(["group","level"]):
        assert len(part)==63
        best=part.loc[part.errors.idxmin()]
        rule=freeze["all_groups"][scheme]["parameters"][str(level)]
        assert all(best[k]==v for k,v in rule.items())
    actions=pd.read_csv(folder/"actions.csv").set_index("window_id").loc[test.window_id]
    model=Controller()
    variants=[("direct_basic",False,False),("direct_conditioned",False,True),
              ("response_basic",True,False),("BOLT",True,True)]
    x=test[list(FIELDS)].to_numpy(float)
    for indexes in blocks(test):
        for name,phys,condition in variants:
            remaining=36*len(indexes)
            for pos,i in enumerate(indexes):
                action=model.select(x[i],len(indexes)-pos-1,remaining,phys,condition)
                assert action==actions[name].iloc[i],(test.window_id.iloc[i],name,action)
                remaining-=action
            assert remaining==0
    expected=json.loads((folder/"results.json").read_text())
    with TemporaryDirectory() as tmp:
        work=Path(tmp)
        for name in ("frozen.json","decision_receipt.json","actions.csv"):
            (work/name).write_bytes((folder/name).read_bytes())
        score_locked(work, ROOT/"results", test, BITS, sha)
        assert expected==json.loads((work/"results.json").read_text())
    methods=expected["method"]
    strongest=expected["base"]
    pair=expected["pairs"][0]
    # The optional manuscript audit checks the two headline BERs, relative effect,
    # absolute error reduction and independent-device interval, at the quoted precision.
    for paper in papers:
        text=Path(paper).read_text().replace(r"\,","").replace(",","").replace("{","").replace("}","")
        for token in [f"{methods[k]['pooled']['ber_pct']:.4f}" for k in (strongest,"BOLT")]+[
                f"{pair['relative_fewer_pct']:.2f}",str(pair["fewer_errors"]),
                *(f"{c:.2f}" for c in pair["ci95"])]:
            assert token in text,(paper,token)
    print("Verified split separation, 63 candidates per stratum, 5,000 online actions, all paired quality results and intervals.")
