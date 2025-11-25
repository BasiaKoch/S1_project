import numpy as np
from scipy.stats import norm
from iminuit import Minuit

def fit_normal_mle(data, initial_mu=None, initial_sigma=None):
    """
    Unbinned normal MLE for a single E0 point.
    Matches the iminuit usage in Matt Kenzie's lectures.
    """

    # Initial guesses
    if initial_mu is None:
        initial_mu = float(np.mean(data))
    if initial_sigma is None:
        initial_sigma = float(np.std(data, ddof=1))

    # Negative log-likelihood
    def nll(mu, sigma):
        if sigma <= 0:
            return np.inf
        return -np.sum(norm.logpdf(data, mu, sigma))

    m = Minuit(nll, mu=initial_mu, sigma=initial_sigma)
    m.errordef = Minuit.LIKELIHOOD

    # sigma must be > 0
    m.limits["sigma"] = (1e-12, None)

    m.migrad()
    m.hesse()

    if not m.valid:
        print("WARNING: normal MLE fit may not have converged.")

    return (
        m.values["mu"],
        m.values["sigma"],
        m.errors["mu"],
        m.errors["sigma"],
        m
    )


import pandas as pd

def fit_individual_energies(data_dict):
    """
    Fit a normal distribution to each energy point (E0) separately
    using unbinned MLE.
    """

    rows = []

    for e0 in sorted(data_dict.keys()):
        data = np.asarray(data_dict[e0])
        mu, sigma, mu_err, sigma_err, _ = fit_normal_mle(data)

        rows.append({
            "E0": float(e0),
            "mu": mu,
            "mu_err": mu_err,
            "sigma": sigma,
            "sigma_err": sigma_err,
        })

    return pd.DataFrame(rows)

from iminuit import Minuit
from scipy.stats import norm
import numpy as np


def fit_simultaneous_all_energies(data_dict, initial_params=None):
    """
    Simultaneous unbinned MLE fit of all parameters
    {lb, dE, a, b, c} to all energies at once.

    Matches the style and best practices used by Matt Kenzie.
    """

    # ------------------------------------------------------------
    # Default starting values (reasonable, stable)
    # ------------------------------------------------------------
    if initial_params is None:
        initial_params = dict(
            lb=1.0,
            dE=0.0,
            a=0.5,
            b=1.0,
            c=0.05,
        )

    # ------------------------------------------------------------
    # Define negative log-likelihood
    # ------------------------------------------------------------
    def nll(lb, dE, a, b, c):

        if a <= 0 or b <= 0 or c <= 0:
            return np.inf

        total = 0.0

        for e0, arr in data_dict.items():

            mu = lb * e0 + dE

            sigma_rel_sq = (a / np.sqrt(e0))**2 + (b / e0)**2 + c**2
            sigma = e0 * np.sqrt(sigma_rel_sq)

            if sigma <= 0:
                return np.inf

            total -= np.sum(norm.logpdf(arr, mu, sigma))

        return total

    # ------------------------------------------------------------
    # Minimize using Minuit
    # ------------------------------------------------------------
    m = Minuit(nll, **initial_params)
    m.errordef = Minuit.LIKELIHOOD

    # Physical constraints
    m.limits["a"] = (1e-12, None)
    m.limits["b"] = (1e-12, None)
    m.limits["c"] = (1e-12, None)

    m.migrad()
    m.hesse()

    if not m.valid:
        print("WARNING: simultaneous MLE may not have converged.")

    params = {p: m.values[p] for p in ["lb", "dE", "a", "b", "c"]}
    errors = {p: m.errors[p] for p in ["lb", "dE", "a", "b", "c"]}

    return params, errors, m
