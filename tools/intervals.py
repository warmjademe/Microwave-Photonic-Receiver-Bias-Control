import numpy as np

def device_interval(f,e1,e0):
    rng=np.random.default_rng(12091)
    a=np.zeros(10000);b=np.zeros_like(a)
    ua=0;ub=0;tie=0
    for _,s in f.groupby('width_GHz'):
        av=[];bv=[]
        for _,group in s.groupby('device_id'):
            x=e1[group.index].sum();y=e0[group.index].sum()
            av.append(x);bv.append(y);ua+=int(x<y);ub+=int(x>y);tie+=int(x==y)
        ii=rng.integers(len(av),size=(len(a),len(av)))
        a+=np.asarray(av)[ii].sum(1);b+=np.asarray(bv)[ii].sum(1)
    return dict(relative_pct=100*(1-e1.sum()/e0.sum()),ci=np.quantile(100*(1-a/b),[.025,.975]).tolist(),
                devices_fewer=ua,devices_more=ub,devices_equal=tie)
