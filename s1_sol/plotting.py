"""Plotting utilities for the analysis"""

import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def setup_plot_style():
    """
    Set up consistent plot styling for all figures

    Call this at the beginning of your notebook
    """
    plt.rcParams['figure.figsize'] = (6.4, 4.8)
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 11
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['legend.fontsize'] = 9

# -------------- 1.1 --------------------

def plot_residuals_total(df):

    fig, ax = plt.subplots(figsize=(6.4, 4.8)) #create new matplotlib figure and axes 

    residuals = df['E_rec'] - df['E_true'] #residuals for each event 

    ax.hist(residuals, bins=50, alpha=0.7, edgecolor='black') #plot histogram of residuals
    ax.set_xlabel('$E_{rec} - E_{true}$ [GeV]') 
    ax.set_ylabel('Counts')
    ax.set_title('Energy Residuals (All Data)')
    ax.grid(True, alpha=0.3)

    return fig, ax #return the figure and axes objects

# -------------- 1.2 --------------------

def plot_residuals_by_energy(data_dict):

    fig, ax = plt.subplots(figsize=(6.4, 4.8)) 

    colors = plt.cm.viridis(np.linspace(0, 1, len(data_dict))) #generate one color per group

    for i, (e0, e_measurements) in enumerate(sorted(data_dict.items())): #loop over each true energy 
        residuals = e_measurements - e0 #residuals per goup
        ax.hist(residuals, bins=30, alpha=0.5, label=f'$E_0$ = {e0} GeV',
                color=colors[i], edgecolor='black', linewidth=0.5)

    ax.set_xlabel('$E - E_0$ [GeV]')
    ax.set_ylabel('Counts')
    ax.set_title('Energy Residuals by True Energy')
    ax.legend()
    ax.grid(True, alpha=0.3)

    return fig, ax


# -------------- 1.3 --------------------

def plot_sample_statistics(stats_df, savepath="figs/Figure1.3.pdf"):
   
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))

    
    # Left subplot: sample mean vs E0
    axes[0].errorbar(
        stats_df['E0'], stats_df['mean'],
        yerr=stats_df['mean_err'],
        fmt='o', capsize=4
    )
    axes[0].set_xlabel(r"$E_0$ [GeV]")
    axes[0].set_ylabel(r"$\hat{\mu}_{\rm samp}$ [GeV]")
    axes[0].set_title("Sample Means vs True Energy")
    axes[0].grid(True, alpha=0.3)

    # Right subplot: sample std dev vs E0
    axes[1].errorbar(
        stats_df['E0'], stats_df['std'],
        yerr=stats_df['std_err'],
        fmt='o', capsize=4
    )
    axes[1].set_xlabel(r"$E_0$ [GeV]")
    axes[1].set_ylabel(r"$\hat{\sigma}_{\rm samp}$ [GeV]")
    axes[1].set_title("Sample Std Dev vs True Energy")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()

    # Ensure directory exists and save
    save_dir = os.path.dirname(savepath)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    fig.savefig(savepath)

    return fig, axes



#  --------------1.4---------------------

def plot_rescaled_with_fits_and_bands(
    stats_df,
    lam, dE, a, b, c,
    lam_bs, dE_bs, a_bs, b_bs, c_bs,
    savepath="figs/Figure1.4.pdf"
):

    E0 = stats_df["E0"].values
    mean_bias     = stats_df["mean"] - E0
    mean_bias_err = stats_df["mean_err"]

    sigma_rel     = stats_df["std"] / E0
    sigma_rel_err = stats_df["std_err"] / E0

    # Smooth grid
    E0_smooth = np.linspace(E0.min(), E0.max(), 300)

    # Central curves
    mean_curve = (lam - 1) * E0_smooth + dE
    sigma_curve = np.sqrt(
        (a / np.sqrt(E0_smooth))**2 +
        (b / E0_smooth)**2 + c**2
    )

    # Bootstrap bands
    mean_band_lo, mean_band_hi = [], []
    sigma_band_lo, sigma_band_hi = [], []

    for e in E0_smooth:
        bias_samples = (lam_bs - 1) * e + dE_bs
        width_samples = np.sqrt(
            (a_bs / np.sqrt(e))**2 +
            (b_bs / e)**2 + c_bs**2
        )

        mean_band_lo.append(np.percentile(bias_samples, 16))
        mean_band_hi.append(np.percentile(bias_samples, 84))

        sigma_band_lo.append(np.percentile(width_samples, 16))
        sigma_band_hi.append(np.percentile(width_samples, 84))

    # --- Plot ---
    fig, ax = plt.subplots(1, 2, figsize=(12.8, 4.8))

    # Mean bias
    ax[0].plot(E0, mean_bias, "o")
    ax[0].plot(E0_smooth, mean_curve, "r-")
    ax[0].fill_between(E0_smooth, mean_band_lo, mean_band_hi,
                       color="r", alpha=0.3)
    ax[0].set_xlabel("$E_0$ [GeV]")
    ax[0].set_ylabel("$\\hat{\\mu} - E_0$")
    ax[0].set_title("Mean Bias vs $E_0$")
    ax[0].grid(alpha=0.3)

    # Width
    ax[1].plot(E0, sigma_rel, "o")
    ax[1].plot(E0_smooth, sigma_curve, "r-")
    ax[1].fill_between(E0_smooth, sigma_band_lo, sigma_band_hi,
                       color="r", alpha=0.3)
    ax[1].set_xlabel("$E_0$ [GeV]")
    ax[1].set_ylabel("$\\hat{\\sigma} / E_0$")
    ax[1].set_title("Relative Width vs $E_0$")
    ax[1].grid(alpha=0.3)

    os.makedirs(os.path.dirname(savepath), exist_ok=True)
    fig.savefig(savepath)

    return fig, ax

# ------------------------2.1 -------------------------------

def plot_individual_fits_overlaid(data_dict, indiv_fits_df, savepath='figs/Figure2.1.pdf'):
#    Plot individual normal fits overlaid on residual histograms (Figure 2.1)

    from scipy.stats import norm

    fig, ax = plt.subplots(1, 2, figsize=(12.8, 4.8))

    e0_values = sorted(data_dict.keys())
    colors = plt.cm.viridis(np.linspace(0, 1, len(e0_values)))

    bin_edges = np.linspace(-15, 15, 50)
    bin_width = bin_edges[1] - bin_edges[0]
    x_curve = np.linspace(-15, 15, 200)

    # LEFT: Overlaid histograms with fitted curves
    for i, e0 in enumerate(e0_values):
        residuals = data_dict[e0] - e0
        ax[0].hist(residuals, bins=bin_edges, alpha=0.4, color=colors[i],
                   label=f'$E_0$ = {e0} GeV', edgecolor='none')

        row = indiv_fits_df[indiv_fits_df['E0'] == e0].iloc[0]
        mu_res = row['mu'] - e0
        y_curve = len(residuals) * bin_width * norm.pdf(x_curve, mu_res, row['sigma'])
        ax[0].plot(x_curve, y_curve, color=colors[i], linewidth=2)

    ax[0].set_xlabel('$E - E_0$ [GeV]')
    ax[0].set_ylabel('Counts')
    ax[0].legend(fontsize=8)
    ax[0].grid(True, alpha=0.3)

    # RIGHT: Combined with sum of fits
    all_residuals = np.concatenate([data_dict[e0] - e0 for e0 in e0_values])
    ax[1].hist(all_residuals, bins=bin_edges, alpha=0.7, color='gray',
               edgecolor='black', label='All data')

    y_total = np.zeros_like(x_curve)
    for e0 in e0_values:
        row = indiv_fits_df[indiv_fits_df['E0'] == e0].iloc[0]
        mu_res = row['mu'] - e0
        y_total += len(data_dict[e0]) * bin_width * norm.pdf(x_curve, mu_res, row['sigma'])

    ax[1].plot(x_curve, y_total, 'r-', linewidth=2, label='Sum of fits')
    ax[1].set_xlabel('$E - E_0$ [GeV]')
    ax[1].set_ylabel('Counts')
    ax[1].legend()
    ax[1].grid(True, alpha=0.3)

    fig.tight_layout()
    save_dir = os.path.dirname(savepath)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    fig.savefig(savepath)

    return fig, ax

# ---------------- 2.2 ---------------------


def plot_indiv_rescaled_with_fits_and_bands(
    indiv_df,
    lam, dE, a, b, c,
    lam_bs, dE_bs, a_bs, b_bs, c_bs,
    savepath="figs/Figure2.2.pdf"
):
    """
    Figure 2.2:
    Individual-MLE-based LS curves + bootstrap bands.
    Same structure as Figure 1.4 but using:
      - μ_indiv, σ_indiv, μ_err_indiv, σ_err_indiv
      - LS fits to those individual MLEs
      - bootstrap from the individual-MLE pipeline
    """

    E0 = indiv_df["E0"].values
    mean_bias     = indiv_df["mu"] - E0
    mean_bias_err = indiv_df["mu_err"]

    sigma_rel     = indiv_df["sigma"] / E0
    sigma_rel_err = indiv_df["sigma_err"] / E0

    # Smooth grid
    E0_smooth = np.linspace(E0.min(), E0.max(), 300)

    # Central LS curves
    mean_curve = (lam - 1) * E0_smooth + dE
    sigma_curve = np.sqrt(
        (a / np.sqrt(E0_smooth))**2 +
        (b / E0_smooth)**2 + c**2
    )

    # Bootstrap bands (16th–84th percentiles)
    mean_band_lo, mean_band_hi = [], []
    sigma_band_lo, sigma_band_hi = [], []

    for e in E0_smooth:
        bias_samples = (lam_bs - 1) * e + dE_bs
        width_samples = np.sqrt(
            (a_bs / np.sqrt(e))**2 +
            (b_bs / e)**2 + c_bs**2
        )

        mean_band_lo.append(np.percentile(bias_samples, 16))
        mean_band_hi.append(np.percentile(bias_samples, 84))

        sigma_band_lo.append(np.percentile(width_samples, 16))
        sigma_band_hi.append(np.percentile(width_samples, 84))

# --- Plot ---

    fig, ax = plt.subplots(1, 2, figsize=(12.8, 4.8))

    # Mean bias
    ax[0].plot(E0, mean_bias, "o")
    ax[0].plot(E0_smooth, mean_curve, "r-")
    ax[0].fill_between(E0_smooth, mean_band_lo, mean_band_hi,
                       color="r", alpha=0.3)

    ax[0].set_xlabel("$E_0$ [GeV]")
    ax[0].set_ylabel("$\\hat{\\mu}_{\\rm indiv} - E_0$")
    ax[0].set_title("Individual MLE: Mean Bias vs $E_0$")
    ax[0].grid(alpha=0.3)

    # Width
    ax[1].plot(E0, sigma_rel, "o")
    ax[1].plot(E0_smooth, sigma_curve, "r-")
    ax[1].fill_between(E0_smooth, sigma_band_lo, sigma_band_hi,
                       color="r", alpha=0.3)

    ax[1].set_xlabel("$E_0$ [GeV]")
    ax[1].set_ylabel("$\\hat{\\sigma}_{\\rm indiv} / E_0$")
    ax[1].set_title("Individual MLE: Relative Width vs $E_0$")
    ax[1].grid(alpha=0.3)

    os.makedirs(os.path.dirname(savepath), exist_ok=True)
    fig.savefig(savepath)

    return fig, ax



# ---------------- 3.1 ---------------------

def plot_simultaneous_fit_with_bands(
    data_dict, params, errors,
    boot_lb, boot_dE, boot_a, boot_b, boot_c,
    savepath="figs/Figure3.1.pdf"
):
    """
    Figure 3.1: Simultaneous MLE fit with bootstrap error bands.
    """

    lam = params["lb"]
    dE = params["dE"]
    a = params["a"]
    b = params["b"]
    c = params["c"]

    E0_vals = np.array(sorted(data_dict.keys()))
    means = np.array([np.mean(data_dict[e0]) for e0 in E0_vals])
    stds  = np.array([np.std(data_dict[e0], ddof=1) for e0 in E0_vals])

    E0_smooth = np.linspace(E0_vals.min(), E0_vals.max(), 300)

    # Central model
    mu_cent = lam * E0_smooth + dE
    sig_cent = E0_smooth * np.sqrt(
        (a/np.sqrt(E0_smooth))**2 + (b/E0_smooth)**2 + c**2
    )

    # Bootstrap bands
    mu_band  = []
    sig_band = []

    for i in range(len(boot_lb)):
        mu_i = boot_lb[i] * E0_smooth + boot_dE[i]
        sig_i = E0_smooth * np.sqrt(
            (boot_a[i]/np.sqrt(E0_smooth))**2 +
            (boot_b[i]/E0_smooth)**2 +
            boot_c[i]**2
        )
        mu_band.append(mu_i - E0_smooth)
        sig_band.append(sig_i / E0_smooth)

    mu_band = np.vstack(mu_band)
    sig_band = np.vstack(sig_band)

    mu_lo, mu_hi = np.percentile(mu_band, [16, 84], axis=0)
    sig_lo, sig_hi = np.percentile(sig_band, [16, 84], axis=0)

    # --- Plot ---
    fig, ax = plt.subplots(1, 2, figsize=(12.8,4.8))

    # μ(E0) − E0
    ax[0].plot(E0_vals, means - E0_vals, "o")
    ax[0].plot(E0_smooth, mu_cent - E0_smooth, "r-")
    ax[0].fill_between(E0_smooth, mu_lo, mu_hi, color="r", alpha=0.3)
    ax[0].set_xlabel("$E_0$")
    ax[0].set_ylabel("$\\mu_E - E_0$")
    ax[0].set_title("Simultaneous Fit: Mean Bias")
    ax[0].grid(alpha=0.3)

    # σ(E0) / E0
    ax[1].plot(E0_vals, stds / E0_vals, "o")
    ax[1].plot(E0_smooth, sig_cent / E0_smooth, "r-")
    ax[1].fill_between(E0_smooth, sig_lo, sig_hi, color="r", alpha=0.3)
    ax[1].set_xlabel("$E_0$")
    ax[1].set_ylabel("$\\sigma_E / E_0$")
    ax[1].set_title("Simultaneous Fit: Relative Width")
    ax[1].grid(alpha=0.3)

    os.makedirs(os.path.dirname(savepath), exist_ok=True)
    fig.savefig(savepath)

    return fig, ax

# ---------------- 3.2 ---------------------

def plot_parameter_comparison(ls_params, ls_errors,
                              indiv_params, indiv_errors,
                              sim_params, sim_errors,
                              savepath="figs/Figure3.2.pdf"):
    """
    Compare parameter estimates with parameters on x-axis.
    Each parameter has its own y-axis scale. Methods shown as different colors.
    """

    # Parameters and their display names
    keys = ["lb", "dE", "a", "b", "c"]
    display = [r"$\lambda$", r"$\Delta$", r"$a$", r"$b$", r"$c$"]

    # Method colors (colorblind-friendly)
    method_colors = ["#0072B2", "#D55E00", "#009E73"]  # Blue, Orange, Green
    method_labels = ["Sample LS", "Individual MLE", "Simultaneous MLE"]
    method_markers = ["o", "s", "^"]  # Circle, Square, Triangle

    # X-axis positions for parameters
    x_params = np.arange(len(keys))

    # Horizontal offset for methods at each parameter
    dx = 0.2

    # Create figure
    fig, ax_base = plt.subplots(figsize=(14, 6))

    # Plot each parameter with its own y-axis
    for i, (key, label) in enumerate(zip(keys, display)):
        # Create new y-axis (or use base for first parameter)
        if i == 0:
            ax = ax_base
        else:
            ax = ax_base.twinx()
            # Offset the spine for parameters beyond the second
            if i >= 2:
                ax.spines['right'].set_position(('outward', 60 * (i - 1)))

        # Get values for this parameter from all methods
        values = [ls_params[key], indiv_params[key], sim_params[key]]
        errors = [ls_errors[key], indiv_errors[key], sim_errors[key]]

        # Plot each method at this parameter position
        for j, (val, err, color, marker, method) in enumerate(
            zip(values, errors, method_colors, method_markers, method_labels)
        ):
            x_offset = (j - 1) * dx  # Center around parameter position
            ax.errorbar(
                x_params[i] + x_offset, val, yerr=err,
                fmt=marker, color=color,
                markersize=10, capsize=5,
                linewidth=2.5, elinewidth=2,
                markeredgewidth=2, markeredgecolor='white',
                label=method if i == 0 else None,  # Only label once
                zorder=10
            )

        # Y-axis formatting - each parameter gets its own scale
        ax.set_ylabel(label, fontsize=14, fontweight='bold', rotation=0,
                     labelpad=20, va='center')
        ax.tick_params(axis='y', labelsize=10)

        # Set y-limits with appropriate padding
        all_vals = values
        all_errs = errors
        y_min = min(all_vals) - max(all_errs) * 3.5
        y_max = max(all_vals) + max(all_errs) * 3.5
        ax.set_ylim(y_min, y_max)

        # Position y-axis for this parameter
        if i == 0:
            # First parameter: left y-axis
            ax.yaxis.set_label_position('left')
            ax.yaxis.tick_left()
            ax.spines['left'].set_linewidth(2)
        elif i == 1:
            # Second parameter: right y-axis
            ax.yaxis.set_label_position('right')
            ax.yaxis.tick_right()
            ax.spines['right'].set_linewidth(2)
        else:
            # Additional parameters: offset right axes
            ax.yaxis.set_label_position('right')
            ax.yaxis.tick_right()
            ax.spines['right'].set_linewidth(2)

        # Add subtle background shading for this parameter's region
        ax_base.axvspan(i - 0.4, i + 0.4, alpha=0.03, color='gray', zorder=0)

    # X-axis formatting (only on base axis)
    ax_base.set_xticks(x_params)
    ax_base.set_xticklabels(display, fontsize=13, fontweight='bold')
    ax_base.set_xlabel("Parameter", fontsize=13, fontweight='bold')
    ax_base.set_xlim(-0.6, len(keys) - 0.4)

    # Add vertical separators between parameters
    for i in range(1, len(keys)):
        ax_base.axvline(x=i - 0.5, color='gray', linestyle='--',
                       linewidth=1, alpha=0.3, zorder=1)

    # Grid
    ax_base.grid(True, axis='x', alpha=0.2, linestyle='-', zorder=0)
    ax_base.set_axisbelow(True)

    # Title
    ax_base.set_title("Parameter Estimates Across Methods\n(Each parameter has independent y-axis scale)",
                      fontsize=14, fontweight='bold', pad=20)

    # Legend for methods
    ax_base.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12),
                  ncol=3, fontsize=11, framealpha=0.95, edgecolor='black',
                  title='Estimation Method', title_fontsize=12)

    # Adjust layout to accommodate right-side spines
    plt.subplots_adjust(right=0.82, bottom=0.15)

    # Save
    os.makedirs(os.path.dirname(savepath), exist_ok=True)
    fig.savefig(savepath, bbox_inches="tight", dpi=300)

    return fig, ax_base


#---------------- 4.1 ---------------------


def plot_bootstrap_histograms(boot_ls, boot_ind, boot_sim,
                              savepath="figs/Figure4.1.pdf"):
    
    keys    = ["lb", "dE", "a", "b", "c"]
    labels  = [r"$\lambda$", r"$\Delta$", "a", "b", "c"]

    # Higher DPI + same layout
    fig, axes = plt.subplots(2, 3, figsize=(19.2, 9.6), dpi=150)

    # Hide unused subplot
    axes[0, 2].set_visible(False)

    positions = [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)]

    # Stronger, clearer colours
    colors = {
        "ls":  "#1f77b4",   # deep blue
        "ind": "#d62728",   # red
        "sim": "#2ca02c",   # green
    }

    for i, (k, lab) in enumerate(zip(keys, labels)):
        row, col = positions[i]
        ax = axes[row, col]

        vals_ls  = np.asarray(boot_ls[k])
        vals_ind = np.asarray(boot_ind[k])
        vals_sim = np.asarray(boot_sim[k])

        all_vals = np.concatenate([vals_ls, vals_ind, vals_sim])
        bins = np.linspace(all_vals.min(), all_vals.max(), 40)

        # Thicker, more visible lines + slight alpha for visibility
        ax.hist(vals_ls,  bins=bins, histtype="step", density=True,
                color=colors["ls"], label="Sample LS",
                linewidth=2.0, alpha=0.9)
        ax.hist(vals_ind, bins=bins, histtype="step", density=True,
                color=colors["ind"], label="Individual MLE",
                linewidth=2.0, alpha=0.9)
        ax.hist(vals_sim, bins=bins, histtype="step", density=True,
                color=colors["sim"], label="Simultaneous MLE",
                linewidth=2.0, alpha=0.9)

        ax.set_xlabel(lab, fontsize=13)
        ax.grid(alpha=0.25)

        if i == 0:
            ax.set_ylabel("Density", fontsize=13)

    # Legend in the last subplot (same place)
    axes[1, 2].legend(loc="best", fontsize=11, frameon=False)

    fig.tight_layout()

    save_dir = os.path.dirname(savepath)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    fig.savefig(savepath, bbox_inches="tight")
    return fig, axes



#---------------- 4.2 ---------------------

def plot_bootstrap_comparison(ls_params, ls_errors,
                              indiv_params, indiv_errors,
                              sim_params, sim_errors,
                              boot_ls, boot_ind, boot_sim,
                              savepath="figs/Figure4.2.pdf"):
    """
    Compare original vs bootstrap estimates with parameters on x-axis.
    Each parameter has its own y-axis scale.
    """

    keys = ["lb", "dE", "a", "b", "c"]
    labels = [r"$\lambda$", r"$\Delta$", r"$a$", r"$b$", r"$c$"]

    # Method colors
    method_colors = ["#0072B2", "#D55E00", "#009E73"]  # Blue, Orange, Green
    method_labels = ["Sample LS", "Individual MLE", "Simultaneous MLE"]

    # Bootstrap means + stds
    def boot_stats(boot_dict):
        means = [np.mean(boot_dict[k]) for k in keys]
        stds  = [np.std(boot_dict[k], ddof=1) for k in keys]
        return means, stds

    ls_boot_mean, ls_boot_std = boot_stats(boot_ls)
    ind_boot_mean, ind_boot_std = boot_stats(boot_ind)
    sim_boot_mean, sim_boot_std = boot_stats(boot_sim)

    # X-axis positions for parameters
    x_params = np.arange(len(keys))

    # Create figure
    fig, ax_base = plt.subplots(figsize=(14, 6))

    # Offset for original vs bootstrap within each method
    dx_method = 0.15  # spacing between methods
    dx_type = 0.05    # spacing between original and bootstrap

    # Plot each parameter with its own y-axis
    for i, (key, label) in enumerate(zip(keys, labels)):
        # Create new y-axis (or use base for first parameter)
        if i == 0:
            ax = ax_base
        else:
            ax = ax_base.twinx()
            # Offset the spine for parameters beyond the second
            if i >= 2:
                ax.spines['right'].set_position(('outward', 60 * (i - 1)))

        # Original estimates for all methods
        orig_vals = [ls_params[key], indiv_params[key], sim_params[key]]
        orig_errs = [ls_errors[key], indiv_errors[key], sim_errors[key]]

        # Bootstrap estimates for all methods
        boot_vals = [ls_boot_mean[i], ind_boot_mean[i], sim_boot_mean[i]]
        boot_errs = [ls_boot_std[i], ind_boot_std[i], sim_boot_std[i]]

        # Plot each method (original and bootstrap)
        for j, (orig_val, orig_err, boot_val, boot_err, color, method) in enumerate(
            zip(orig_vals, orig_errs, boot_vals, boot_errs, method_colors, method_labels)
        ):
            # Calculate x-positions
            # Methods spread out: -0.3, 0, +0.3
            # Within each method: original slightly left, bootstrap slightly right
            x_center = x_params[i] + (j - 1) * dx_method
            x_orig = x_center - dx_type
            x_boot = x_center + dx_type

            # Plot original (circle)
            ax.errorbar(
                x_orig, orig_val, yerr=orig_err,
                fmt='o', color=color,
                markersize=9, capsize=4,
                linewidth=2, elinewidth=1.5,
                markeredgewidth=1.5, markeredgecolor='white',
                label=f'{method}' if i == 0 else None,
                zorder=10
            )

            # Plot bootstrap (triangle)
            ax.errorbar(
                x_boot, boot_val, yerr=boot_err,
                fmt='^', color=color,
                markersize=9, capsize=4,
                linewidth=2, elinewidth=1.5,
                alpha=0.7,
                markeredgewidth=1.5, markeredgecolor='white',
                label=f'{method} (Bootstrap)' if i == 0 else None,
                zorder=9
            )

        # Y-axis formatting - each parameter gets its own scale
        ax.set_ylabel(label, fontsize=14, fontweight='bold', rotation=0,
                     labelpad=20, va='center')
        ax.tick_params(axis='y', labelsize=10)

        # Set y-limits
        all_vals = orig_vals + boot_vals
        all_errs = orig_errs + boot_errs
        y_min = min(all_vals) - max(all_errs) * 3.5
        y_max = max(all_vals) + max(all_errs) * 3.5
        ax.set_ylim(y_min, y_max)

        # Position y-axis
        if i == 0:
            ax.yaxis.set_label_position('left')
            ax.yaxis.tick_left()
            ax.spines['left'].set_linewidth(2)
        elif i == 1:
            ax.yaxis.set_label_position('right')
            ax.yaxis.tick_right()
            ax.spines['right'].set_linewidth(2)
        else:
            ax.yaxis.set_label_position('right')
            ax.yaxis.tick_right()
            ax.spines['right'].set_linewidth(2)

        # Add subtle background shading
        ax_base.axvspan(i - 0.45, i + 0.45, alpha=0.03, color='gray', zorder=0)

    # X-axis formatting
    ax_base.set_xticks(x_params)
    ax_base.set_xticklabels(labels, fontsize=13, fontweight='bold')
    ax_base.set_xlabel("Parameter", fontsize=13, fontweight='bold')
    ax_base.set_xlim(-0.65, len(keys) - 0.35)

    # Add vertical separators between parameters
    for i in range(1, len(keys)):
        ax_base.axvline(x=i - 0.5, color='gray', linestyle='--',
                       linewidth=1, alpha=0.3, zorder=1)

    # Grid
    ax_base.grid(True, axis='x', alpha=0.2, linestyle='-', zorder=0)
    ax_base.set_axisbelow(True)

    # Title
    ax_base.set_title("Original vs Bootstrap Parameter Estimates\n(Each parameter has independent y-axis scale)",
                     fontsize=14, fontweight='bold', pad=20)

    # Legend - split into two rows for clarity
    handles, labels_leg = ax_base.get_legend_handles_labels()

    # Reorder: first 3 are Hessian, next 3 are Bootstrap
    from matplotlib.lines import Line2D

    # Create compact legend
    legend_elements = handles
    ax_base.legend(handles=legend_elements,
                  loc='upper center', bbox_to_anchor=(0.5, -0.12),
                  ncol=3, fontsize=9.5, framealpha=0.95, edgecolor='black',
                  columnspacing=1.0, handletextpad=0.5)

    # Adjust layout
    plt.subplots_adjust(right=0.82, bottom=0.18)

    # Save
    os.makedirs(os.path.dirname(savepath), exist_ok=True)
    fig.savefig(savepath, bbox_inches="tight", dpi=300)

    return fig, ax_base


