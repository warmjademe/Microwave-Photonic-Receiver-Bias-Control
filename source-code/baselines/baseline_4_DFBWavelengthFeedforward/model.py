"""Measured DFB coefficients of doi:10.1016/j.infrared.2026.106843; current feedforward."""
import numpy as np

def fit(x,costs):
    # Anchor the wavelength setpoint at 25 C and the receiver's common reference operating bias 36 mA.
    # Published temperature and current slopes, in nm/K and nm/mA.
    def predict(v):
        current=36.0-(.09564/.01623)*(v[:,1]-25.0)
        return np.clip(np.rint(current),25,40).astype(int)
    return predict
