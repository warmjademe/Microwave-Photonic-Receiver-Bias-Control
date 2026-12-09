"""Yin et al. quadratic temperature compensation of bias; one current actuator."""
import numpy as np
from common import ACTIONS

def fit(x,costs):
    coefficients=np.polynomial.polynomial.polyfit(x[:,1]-25.,ACTIONS[costs.argmin(1)],2)
    def predict(v):
        continuous=np.polynomial.polynomial.polyval(v[:,1]-25.,coefficients)
        return np.clip(np.rint(continuous),25,40).astype(int)
    return predict
