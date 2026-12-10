"""Empirical action costs with hierarchical fallback for unsupported calibration cells."""
import numpy as np


def fit_lookup(x, costs, detailed, *, return_costs=False):
    def keys(r):
        rf,temp,trend,current,rss,power,scatter,width,hold = r
        t = int(np.floor((temp+0.5)))
        base = (rf,width,hold)
        out = [(),(rf,),base,(*base,t)]
        if detailed:
            out.extend([(*base,t,int(np.floor(power/2))),
                        (*base,t,int(np.floor(power/2)),int(np.floor(rss)),int(np.sign(trend)),int(current//3))])
        return out
    stats = {}
    for r,y in zip(x,costs):
        for k in keys(r):
            if k not in stats:
                stats[k] = [np.zeros(16),0]
            stats[k][0] += y
            stats[k][1] += 1
    def predict(v):
        rows=[]
        for r in v:
            curve = stats[()][0]/stats[()][1]
            for key in keys(r)[1:]:
                if key in stats:
                    total,count = stats[key]
                    curve=(total+4*curve)/(count+4)
            rows.append(curve if return_costs else curve.argmin())
        return np.asarray(rows) if return_costs else np.asarray(rows)+25
    return predict
