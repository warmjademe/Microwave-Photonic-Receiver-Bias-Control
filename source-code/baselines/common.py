from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
RESULT=ROOT/"work/baselines"
from catalog import METHODS
FIELDS = ('rf_GHz','board_read_C','board_change_60s_K','current_mA',
          'rss_ref_dBm','combined_W','scatter','width_GHz','horizon_s')
ACTIONS = np.arange(25, 41)

def standard(x):
    """Fit using training inputs only. Treat bandwidth as a device spec, including all-pass."""
    def expand(v):
        return np.column_stack((v[:,:7],v[:,8],*[v[:,7]==w for w in (0,50,75,100)]))
    train = expand(x)
    mean,scale = train.mean(0), train.std(0)
    return lambda v: (expand(v)-mean)/np.maximum(scale,1e-6)
