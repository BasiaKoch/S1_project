import numpy as np
from s1_sol.statistics import compute_sample_stats, fit_mean_model_least_squares, fit_width_model_least_squares
from s1_sol.fitting import fit_individual_energies, fit_simultaneous_all_energies


def bootstrap_all_methods(data_dict, n_bootstrap=2500, seed=123, show_progress=True):
    """
    Non-parametric bootstrap of all three analysis methods.
    Follows Kenzie's Lecture 20 resampling style exactly.
    """

    rng = np.random.default_rng(seed)

    keys = ["lb", "dE", "a", "b", "c"]
    boot_ls  = {k: np.zeros(n_bootstrap) for k in keys}
    boot_ind = {k: np.zeros(n_bootstrap) for k in keys}
    boot_sim = {k: np.zeros(n_bootstrap) for k in keys}

    iterator = range(n_bootstrap)
    if show_progress:
        from tqdm import tqdm
        iterator = tqdm(iterator, desc="Bootstrap (all methods)")

    for i in iterator:

        # ---------------------------------------
        # 1. Bootstrap sample (Kenzie style)
        # ---------------------------------------
        boot = {e0: rng.choice(arr, size=len(arr), replace=True)
                for e0, arr in data_dict.items()}

        # ---------------------------------------
        # 2A. Sample-based LS
        # ---------------------------------------
        stats_bs = compute_sample_stats(boot)

        lam_ls, dE_ls, _, _ = fit_mean_model_least_squares(
            stats_bs["E0"].values,
            stats_bs["mean"].values,
            stats_bs["mean_err"].values,
        )

        a_ls, b_ls, c_ls, _, _, _ = fit_width_model_least_squares(
            stats_bs["E0"].values,
            stats_bs["std"].values,
            stats_bs["std_err"].values,
        )

        boot_ls["lb"][i] = lam_ls
        boot_ls["dE"][i] = dE_ls
        boot_ls["a"][i]  = a_ls
        boot_ls["b"][i]  = b_ls
        boot_ls["c"][i]  = c_ls

        # ---------------------------------------
        # 2B. Individual-energy MLE → LS
        # ---------------------------------------
        indiv = fit_individual_energies(boot)

        lam_ind, dE_ind, _, _ = fit_mean_model_least_squares(
            indiv["E0"], indiv["mu"], indiv["mu_err"]
        )

        a_ind, b_ind, c_ind, _, _, _ = fit_width_model_least_squares(
            indiv["E0"], indiv["sigma"], indiv["sigma_err"]
        )

        boot_ind["lb"][i] = lam_ind
        boot_ind["dE"][i] = dE_ind
        boot_ind["a"][i]  = a_ind
        boot_ind["b"][i]  = b_ind
        boot_ind["c"][i]  = c_ind

        # ---------------------------------------
        # 2C. Simultaneous unbinned MLE
        # ---------------------------------------
        params_sim, _, _ = fit_simultaneous_all_energies(boot)

        boot_sim["lb"][i] = params_sim["lb"]
        boot_sim["dE"][i] = params_sim["dE"]
        boot_sim["a"][i]  = params_sim["a"]
        boot_sim["b"][i]  = params_sim["b"]
        boot_sim["c"][i]  = params_sim["c"]

    return boot_ls, boot_ind, boot_sim
