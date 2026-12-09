"""Choose the current with the smallest estimated BER in the multivariable lookup table."""
from lookup import fit_lookup

def fit(x, costs):
    return fit_lookup(x, costs, detailed=True)
