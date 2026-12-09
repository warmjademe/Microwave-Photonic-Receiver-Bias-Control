"""Apply a fixed 40 mA laser bias in every receiver state."""
import numpy as np

def predict(rows):
    return np.full(len(rows), 40, dtype=int)
