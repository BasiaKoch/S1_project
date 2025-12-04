import numpy as np
import pandas as pd
from iminuit import Minuit
from iminuit.cost import LeastSquares

from s1_sol.models import mean_energy_model, width_energy_model


def compute_sample_stats(data_dict): #sample mean, sample std, and their uncertainties
    results = []

    for e0 in sorted(data_dict.keys()):
        x = np.asarray(data_dict[e0])
        N = len(x)

        mean = np.mean(x)
        std = np.std(x, ddof=1)

        mean_err = std / np.sqrt(N)
        std_err = std / np.sqrt(2 * (N - 1))

        results.append({
            "E0": e0,
            "mean": mean,
            "mean_err": mean_err,
            "std": std,
            "std_err": std_err,
            "n": N
        })

    return pd.DataFrame(results)

# ============================================================

def fit_mean_model_least_squares(e0_values, means, mean_errors):
    # chi-square cost function
    ls = LeastSquares(e0_values, means, mean_errors, mean_energy_model)

    # Initial guesses
    m = Minuit(ls, lam=1.0, delta=0.0)

    # minimization
    m.migrad()

    if not m.valid:
        print("WARNING: mean model least squares fit may not have converged.")

    # Extract fit parameters and uncertainties
    lam_fit   = m.values["lam"]
    delta_fit = m.values["delta"]
    lam_err   = m.errors["lam"]
    delta_err = m.errors["delta"]

    return lam_fit, delta_fit, lam_err, delta_err

# ============================================================

def fit_width_model_least_squares(e0_values, stds, std_errors):

    ls = LeastSquares(e0_values, stds, std_errors, width_energy_model)     # chi-square cost function

    m = Minuit(ls, a=0.5, b=0.1, c=0.01) # Initial guesses

    # Constrain a, b, c to be positive for physical interpretability
    m.limits["a"] = (0, None)
    m.limits["b"] = (0, None)
    m.limits["c"] = (0, None)

    m.migrad()

    if not m.valid:
        print("WARNING: width model least squares fit may not have converged.")

    # Extract best-fit parameters
    a_fit = m.values["a"]
    b_fit = m.values["b"]
    c_fit = m.values["c"]

    # Extract uncertainties
    a_err = m.errors["a"]
    b_err = m.errors["b"]
    c_err = m.errors["c"]

    return a_fit, b_fit, c_fit, a_err, b_err, c_err


 