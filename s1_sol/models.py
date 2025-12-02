import numpy as np


def mean_energy_model(E0, lam, delta):
    return lam * E0 + delta


def width_energy_model(E0, a, b, c):
    E0 = np.atleast_1d(E0) #to avoid division by zero
    sigma_over_E0_sq = (a / np.sqrt(E0))**2 + (b / E0)**2 + c**2
    sigma_E = E0 * np.sqrt(sigma_over_E0_sq)

    # Return scalar if input was scalar
    return float(sigma_E) if len(sigma_E) == 1 else sigma_E


def relative_width_squared(E0, a, b, c):
    E0 = np.atleast_1d(E0)
    result = (a / np.sqrt(E0))**2 + (b / E0)**2 + c**2
    return float(result) if len(result) == 1 else result
