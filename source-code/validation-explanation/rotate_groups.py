"""Cross-fit the descriptive 32/40 grouping over the three scoring batches."""
import numpy as np
import pandas as pd
from settings import ACTIONS, FRAME, FREEZE, OUT, score_cube

cube = score_cube()
records = pd.read_csv(FREEZE/"quality_window.csv.gz")
methods = records[records.method.str.startswith("baseline_")]
best = methods.groupby("method").errors.sum().idxmin()
baseline = (methods[(methods.method==best)&(methods["repeat"]==1)]
            .set_index("window_id").loc[FRAME.window_id,"mA"].to_numpy(int))
rows = []
for j in range(3):
    other = np.delete(cube,j,axis=1)
    delta = other[:,:,15]-other[:,:,7]
    pct = 100*delta.mean(1)/47760
    group = np.select([(delta>0).all(1)&(pct>=.1),(delta<0).all(1)&(pct<=-.1)],
                      ["32better","40better"],default="other")
    i = np.arange(len(cube))
    fewer = cube[i,j,baseline-25]-cube[i,j,ACTIONS-25]
    for name in np.unique(group):
        mask=group==name
        rows.append((j+1,name,mask.sum(),fewer[mask].sum()))
table=pd.DataFrame(rows,columns=["scored_batch","group","windows","net_fewer"])
table.to_csv(OUT/"rotated_groups.csv",index=False)
print(table.groupby("group").net_fewer.sum().to_string())
