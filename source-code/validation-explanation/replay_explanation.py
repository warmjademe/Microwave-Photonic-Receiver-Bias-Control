"""Time the locked controller and compare each decision with the feasible local minimum."""
import json
import os
import platform
import time
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from settings import ACTIONS, BLOCKS, CURVES, FIELDS, FRAME, MODEL, OUT, X, allocate, predict, score_cube

def timing():
    original = os.sched_getaffinity(0)
    cpu = min(original)
    durations = np.zeros((len(X), 3), np.int64)
    try:
        os.sched_setaffinity(0, {cpu})
        with threadpool_limits(1):
            for _, group in FRAME.assign(long=FRAME.horizon_s>120).groupby(["width_GHz", "long"]):
                MODEL.select(X[group.index[0]], 360, 9)
            for run in range(3):
                for seq in BLOCKS:
                    budget = len(seq)*36
                    for pos, i in enumerate(seq):
                        row, left = X[i], len(seq)-pos-1
                        start = time.perf_counter_ns()
                        current = MODEL.select(row, budget, left)
                        durations[i,run] = time.perf_counter_ns()-start
                        assert current == ACTIONS[i]
                        budget -= current
                    assert budget == 0
    finally:
        os.sched_setaffinity(0, original)
    pd.DataFrame(durations, index=FRAME.window_id,
                 columns=["run1_ns", "run2_ns", "run3_ns"]).to_csv(OUT/"time.csv.gz")
    return {"cpu":cpu, "kernel":platform.release(), "runs_mean_ms":(durations.mean(0)/1e6).tolist(),
            "pooled_mean_ms":durations.mean()/1e6, "pooled_p50_ms":np.median(durations)/1e6,
            "pooled_p95_ms":np.percentile(durations,95)/1e6, "pooled_p95_window_means_ms":np.percentile(durations.mean(1),95)/1e6,
            "measurements":durations.size}

def replay():
    # Verify the online model and every new frozen curve before looking at outcomes.
    np.testing.assert_allclose(predict(X), CURVES, rtol=1e-10, atol=1e-10)
    cube = score_cube()
    def local(i,budget,left):
        first, last = max(25,budget-40*left), min(40,budget-25*left)
        return first+int(np.argmin(CURVES[i,first-25:last-24]))
    def choose(i,budget,left):
        key = str(2*(int(X[i,7])+1)+int(X[i,8]>120))
        return allocate(X[i],CURVES[i],left,budget,*MODEL.budget[key],False)
    branches = []
    greedy = np.zeros(len(X),int)
    forced = strict = 0
    for seq in BLOCKS:
        budget = greedy_budget = 36*len(seq)
        for pos,i in enumerate(seq):
            left = len(seq)-pos-1
            actual, alternative = ACTIONS[i], local(i,budget,left)
            assert actual == choose(i,budget,left)
            greedy[i] = local(i,greedy_budget,left)
            greedy_budget -= greedy[i]
            if min(40,budget-25*left) == max(25,budget-40*left):
                forced += 1
            if actual != alternative:
                margin = CURVES[i,actual-25]-CURVES[i,alternative-25]
                strict += int(margin > 1e-9)
                suffix = seq[pos:]
                alternate = [alternative]
                remainder = budget-alternative
                for j,h in enumerate(suffix[1:]):
                    value = choose(h,remainder,len(suffix)-j-2)
                    remainder -= value
                    alternate.append(value)
                assert remainder==0 and sum(alternate) == ACTIONS[suffix].sum()
                difference = cube[suffix,:,np.array(alternate)-25]-cube[suffix,:,ACTIONS[suffix]-25]
                branches.append({"window_id":FRAME.window_id[i], "suffix_length":len(suffix),
                    "actual_currents":",".join(map(str,ACTIONS[suffix])), "alternative_currents":",".join(map(str,alternate)),
                    "current_cost_pp":margin, "saved_now":int(difference[0].sum()),
                    "saved_later":int(difference[1:].sum()), "saved_total":int(difference.sum())})
            budget -= actual
        assert budget==greedy_budget==0
    b = pd.DataFrame(branches)
    b.to_csv(OUT/"suffix_replay.csv.gz",index=False)
    eligible = b[(b.saved_now<0)&(b.saved_total>0)].copy()
    eligible["distance"] = abs(eligible.saved_total-eligible.saved_total.median())
    median = eligible.sort_values(["distance","window_id"]).iloc[0].to_dict()
    return {"full_errors":int(cube[np.arange(len(X)),:,ACTIONS-25].sum()),
            "greedy_errors":int(cube[np.arange(len(X)),:,greedy-25].sum()),
            "forced":forced,"different":len(b),"strict":strict,"worse_now":int((b.saved_now<0).sum()),
            "worse_now_better_total":len(eligible), "median_case":median}

def check_physics():
    draws = pd.read_csv(os.environ["BOLT_TEMPERATURE_INPUTS"],float_precision="round_trip")
    x = draws[list(FIELDS)].to_numpy(float)
    q = predict(x)
    draws["predicted_delta_pp"] = q[:,15]-q[:,7]
    draws["same_sign"] = np.sign(draws.predicted_delta_pp)==np.sign(draws.observed_delta_pp)
    groups = (draws.query("readout_draw==0").groupby(["input_dBm", "target_C"], as_index=False)
                   .agg(observed=("observed_delta_pp","mean"),predicted=("predicted_delta_pp","mean"),
                        n=("device_id","size"),correct=("same_sign","sum")))
    groups.to_csv(OUT/"temperature_groups.csv",index=False)

if __name__=="__main__":
    metrics = {"timing":timing(), "budget":replay()}
    check_physics()
    (OUT/"budget_and_timing.json").write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))
