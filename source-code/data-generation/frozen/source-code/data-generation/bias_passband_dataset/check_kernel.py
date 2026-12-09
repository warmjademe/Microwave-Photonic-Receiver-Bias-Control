"""Require exact complex responses before using the single-response calculation."""
from itertools import product
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'temperature_edge_pilot'))
from edge import Chain,config,pilot
from native_phase import source_responses
from production_kernel import source_full


if __name__=='__main__':
    rng=np.random.default_rng(691244)
    powers=['k','sigma','rin','incident_W','dc_signal_A']
    count=0
    for freq,width in product((3,14,16),(50,75,100)):
        spec,device,_=config(80100+freq)
        c=Chain(device,spec,freq,width,np.full(64,rng.uniform(-.04,.04)))
        for temp in (24,28,32):
            ma=np.arange(25,41)
            j=temp+rng.uniform(-.8,2,(16,64))
            old=source_responses(c,j,temp,temp,ma)['source_full']
            new=source_full(c,j,temp,temp,ma)['source_full']
            for key in powers:
                np.testing.assert_array_equal(getattr(old,key),getattr(new,key))
            count+=1
    print(count,'paired cases, all 16 actions, complex responses and noise arrays exactly reproduced')
