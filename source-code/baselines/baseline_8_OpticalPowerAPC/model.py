"""LTC5100 automatic power control, Eq. 19 and Fig. 25; current DAC interface."""
import numpy as np

def select(current,read_power,target,log_slope):
    accumulator=float(current)
    for _ in range(7):
        applied=int(np.clip(np.rint(accumulator),25,40))
        log_error=np.log(target)-np.log(read_power(applied))
        accumulator=float(np.clip(accumulator+0.5*log_error/log_slope,25,40))
    return int(np.rint(accumulator))
