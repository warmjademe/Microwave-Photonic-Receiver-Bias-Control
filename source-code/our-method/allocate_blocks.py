"""Apply one budget rule sequentially to each prespecified receiver block."""
import numpy as np
from numba import njit
from kernels import allocate


@njit
def allocate_blocks(x, curve, order, offsets, table, coef):
    action = np.empty(len(x), dtype=np.int64)
    for block in range(len(offsets) - 1):
        start, end = offsets[block:block + 2]
        remaining = 36 * (end - start)
        for pos in range(start, end):
            index = order[pos]
            chosen = allocate(x[index], curve[index], end-pos-1, remaining, table, coef, False)
            action[index] = chosen
            remaining -= chosen
        assert remaining == 0
    return action
