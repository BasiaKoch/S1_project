# API Reference

Complete reference for all functions in the `s1_sol` package.

## Table of Contents

- [data_loader](#data_loader)
- [models](#models)
- [statistics](#statistics)
- [fitting](#fitting)
- [bootstrap](#bootstrap)
- [plotting](#plotting)

---

## data_loader

Module for loading and organizing calibration data.

### `load_sample_data(filepath='sample.csv')`

Load calibration data from CSV file.

**Parameters:**
- `filepath` (str): Path to CSV file. Default: `'sample.csv'`

**Returns:**
- `df` (pd.DataFrame): Full dataset with columns `['E_true', 'E_rec']`
- `data_dict` (dict): Mapping E₀ → numpy array of measurements
- `e0_values` (np.ndarray): Array of unique energy points, sorted

**Raises:**
- `ValueError`: If required columns missing from CSV

**Example:**
```python
df, data_dict, e0_values = load_sample_data('../sample.csv')
print(e0_values)  # [20 30 40 50 60 70 80]
print(data_dict[50].shape)  # (1000,)
```

---

## models

Parametric models for detector response.

### `mean_energy_model(E0, lam, delta)`

Mean response model: μ_E = λ·E₀ + Δ

**Parameters:**
- `E0` (float or array): True energy values
- `lam` (float): Energy scale parameter λ
- `delta` (float): Energy offset parameter Δ

**Returns:**
- `float or array`: Model prediction μ_E

**Example:**
```python
mu = mean_energy_model(50, lam=1.009, delta=2.08)
# mu ≈ 52.53
```

---

### `width_energy_model(E0, a, b, c)`

Width model: σ_E = E₀·√[(a/√E₀)² + (b/E₀)² + c²]

**Parameters:**
- `E0` (float or array): True energy values
- `a` (float): Stochastic term (√GeV)
- `b` (float): Noise term (GeV)
- `c` (float): Constant term (dimensionless)

**Returns:**
- `float or array`: Model prediction σ_E

**Example:**
```python
sigma = width_energy_model(50, a=0.29, b=1.64, c=0.043)
# sigma ≈ 3.43
```

---

## statistics

Sample statistics and least squares fitting.

### `compute_sample_stats(data_dict)`

Compute sample mean, std, and their errors at each E₀.

**Parameters:**
- `data_dict` (dict): Mapping E₀ → array of measurements

**Returns:**
- `pd.DataFrame`: Statistics with columns:
  - `E0`: Energy point
  - `mean`: Sample mean
  - `mean_err`: Standard error on mean
  - `std`: Sample standard deviation (ddof=1)
  - `std_err`: Standard error on std
  - `n`: Sample size

**Formulas:**
```
mean = (1/N) Σxᵢ
std = √[(1/(N-1)) Σ(xᵢ - mean)²]
mean_err = std / √N
std_err = std / √[2(N-1)]
```

**Example:**
```python
stats_df = compute_sample_stats(data_dict)
print(stats_df.iloc[0])
# E0: 20.0, mean: 22.26, mean_err: 0.072, std: 2.27, std_err: 0.051, n: 1000
```

---

### `fit_mean_model_least_squares(e0_values, means, mean_errors)`

Weighted LS fit of mean model: μ_E = λ·E₀ + Δ

**Parameters:**
- `e0_values` (array): Energy points
- `means` (array): Mean values at each E₀
- `mean_errors` (array): Errors on means

**Returns:**
- `lam_fit` (float): Fitted λ parameter
- `delta_fit` (float): Fitted Δ parameter
- `lam_err` (float): Error on λ
- `delta_err` (float): Error on Δ
- `valid` (bool): True if fit converged

**Method:** Minimizes χ² using iminuit.LeastSquares

**Example:**
```python
lam, delta, lam_err, delta_err, valid = fit_mean_model_least_squares(
    stats_df['E0'], stats_df['mean'], stats_df['mean_err']
)
print(f"λ = {lam:.5f} ± {lam_err:.5f}")
```

---

### `fit_width_model_least_squares(e0_values, stds, std_errors)`

Weighted LS fit of width model.

**Parameters:**
- `e0_values` (array): Energy points
- `stds` (array): Standard deviations at each E₀
- `std_errors` (array): Errors on standard deviations

**Returns:**
- `a_fit` (float): Fitted a parameter
- `b_fit` (float): Fitted b parameter
- `c_fit` (float): Fitted c parameter
- `a_err` (float): Error on a
- `b_err` (float): Error on b
- `c_err` (float): Error on c
- `valid` (bool): True if fit converged

**Constraints:** a, b, c constrained to be ≥ 0

**Example:**
```python
a, b, c, a_err, b_err, c_err, valid = fit_width_model_least_squares(
    stats_df['E0'], stats_df['std'], stats_df['std_err']
)
print(f"a = {a:.5f} ± {a_err:.5f}")
```

---

## fitting

Maximum likelihood fitting methods.

### `fit_normal_mle(data, initial_mu=None, initial_sigma=None)`

Unbinned Gaussian MLE for single energy point.

**Parameters:**
- `data` (array): Measurements at single E₀
- `initial_mu` (float, optional): Starting value for μ. Default: sample mean
- `initial_sigma` (float, optional): Starting value for σ. Default: sample std

**Returns:**
- `mu` (float): Fitted mean
- `sigma` (float): Fitted standard deviation
- `mu_err` (float): Error on μ (from Hessian)
- `sigma_err` (float): Error on σ (from Hessian)
- `minuit_obj` (Minuit): Minuit object for diagnostics

**Method:** Minimizes negative log-likelihood using iminuit

**Example:**
```python
mu, sigma, mu_err, sigma_err, m = fit_normal_mle(data_dict[50])
print(f"μ = {mu:.3f} ± {mu_err:.3f}")
print(f"σ = {sigma:.3f} ± {sigma_err:.3f}")
print(f"Valid: {m.valid}")
```

---

### `fit_individual_energies(data_dict)`

Fit normal distribution at each E₀ separately.

**Parameters:**
- `data_dict` (dict): Mapping E₀ → array of measurements

**Returns:**
- `pd.DataFrame`: Results with columns:
  - `E0`: Energy point
  - `mu`: Fitted mean
  - `mu_err`: Error on mean
  - `sigma`: Fitted std
  - `sigma_err`: Error on std

**Example:**
```python
indiv_df = fit_individual_energies(data_dict)
print(indiv_df)
```

---

### `fit_simultaneous_all_energies(data_dict, initial_params=None)`

Simultaneous unbinned MLE fit of all 5 parameters.

**Parameters:**
- `data_dict` (dict): Mapping E₀ → array of measurements
- `initial_params` (dict, optional): Starting values. Keys: `['lb', 'dE', 'a', 'b', 'c']`
  - Default: `{'lb': 1.0, 'dE': 0.0, 'a': 0.5, 'b': 1.0, 'c': 0.05}`

**Returns:**
- `params` (dict): Fitted parameter values
- `errors` (dict): Parameter errors from Hessian
- `minuit_obj` (Minuit): Minuit object for diagnostics

**Constraints:** a, b, c > 0 (enforced)

**Likelihood:**
```
L(λ,Δ,a,b,c) = ∏_{E₀} ∏_j f(Eⱼ | μ_E(E₀), σ_E(E₀))
```

**Example:**
```python
params, errors, m = fit_simultaneous_all_energies(data_dict)
print(f"λ = {params['lb']:.5f} ± {errors['lb']:.5f}")
print(f"Fit valid: {m.valid}, accurate: {m.accurate}")
```

---

## bootstrap

Non-parametric bootstrap implementation.

### `bootstrap_all_methods(data_dict, n_bootstrap=2500, seed=123, show_progress=True)`

Bootstrap all three estimation methods simultaneously.

**Parameters:**
- `data_dict` (dict): Original data mapping E₀ → measurements
- `n_bootstrap` (int): Number of bootstrap replicates. Default: 2500
- `seed` (int): Random seed for reproducibility. Default: 123
- `show_progress` (bool): Show tqdm progress bar. Default: True

**Returns:**
- `boot_ls` (dict): Bootstrap results for Sample LS. Keys: `['lb', 'dE', 'a', 'b', 'c']`, values: arrays of length n_bootstrap
- `boot_ind` (dict): Bootstrap results for Individual MLE
- `boot_sim` (dict): Bootstrap results for Simultaneous MLE
- `convergence` (dict): Convergence flags for each method. Keys:
  - `'ls_mean'`: bool array (n_bootstrap,)
  - `'ls_width'`: bool array
  - `'ind_mean'`: bool array
  - `'ind_width'`: bool array
  - `'sim_mle'`: bool array

**Method:** Stratified bootstrap (resampling within each E₀ group)

**Prints:** Convergence summary showing failure rates

**Example:**
```python
boot_ls, boot_ind, boot_sim, conv = bootstrap_all_methods(
    data_dict, n_bootstrap=2500, seed=123
)

# Access bootstrap distributions
lambda_boot = boot_sim['lb']  # Array of 2500 values
print(f"Bootstrap mean: {lambda_boot.mean():.5f}")
print(f"Bootstrap std: {lambda_boot.std():.5f}")

# Check convergence
print(f"Simultaneous MLE failures: {(~conv['sim_mle']).sum()}")
```

**Performance:** ~6-7 minutes for 2500 replicates on modern hardware

---

## plotting

Visualization functions for all 10 required figures.

### Common Parameters

Most plotting functions accept:
- `savepath` (str): Path to save figure (PDF format)

Most return:
- `fig` (Figure): Matplotlib figure object
- `ax` or `axes`: Matplotlib axes object(s)

---

### `setup_plot_style()`

Configure consistent matplotlib styling.

**Parameters:** None

**Returns:** None (modifies global plt.rcParams)

**Usage:** Call once at the beginning of notebook

**Example:**
```python
from s1_sol.plotting import setup_plot_style
setup_plot_style()
```

---

### `plot_residuals_total(df)`

**Figure 1.1:** Histogram of all residuals E - E₀

**Parameters:**
- `df` (DataFrame): Data with columns `['E_true', 'E_rec']`

**Returns:** `(fig, ax)`

---

### `plot_residuals_by_energy(data_dict)`

**Figure 1.2:** Overlaid residual histograms by E₀

**Parameters:**
- `data_dict` (dict): E₀ → measurements

**Returns:** `(fig, ax)`

---

### `plot_sample_statistics(stats_df, savepath="figs/Figure1.3.pdf")`

**Figure 1.3:** Sample means and stds vs E₀ (two panels)

**Parameters:**
- `stats_df` (DataFrame): Output from `compute_sample_stats()`
- `savepath` (str): Save location

**Returns:** `(fig, axes)`

---

### `plot_rescaled_with_fits_and_bands(stats_df, lam, dE, a, b, c, lam_bs, dE_bs, a_bs, b_bs, c_bs, savepath="figs/Figure1.4.pdf")`

**Figure 1.4:** Sample LS fits with bootstrap bands

**Parameters:**
- `stats_df`: Sample statistics DataFrame
- `lam, dE, a, b, c`: Central fitted parameters
- `lam_bs, dE_bs, a_bs, b_bs, c_bs`: Bootstrap arrays (length n_bootstrap)
- `savepath`: Output path

**Returns:** `(fig, ax)`

**Plots:**
- Left: μ̂ - E₀ with fitted curve and ±1σ band
- Right: σ̂/E₀ with fitted curve and ±1σ band

---

### `plot_individual_fits_overlaid(data_dict, indiv_fits_df, savepath='figs/Figure2.1.pdf')`

**Figure 2.1:** Individual MLE fits overlaid on data

**Parameters:**
- `data_dict`: E₀ → measurements
- `indiv_fits_df`: Output from `fit_individual_energies()`
- `savepath`: Output path

**Returns:** `(fig, ax)`

**Plots:**
- Left: Overlaid histograms with individual Gaussian fits
- Right: Combined histogram with sum of all fits

---

### `plot_indiv_rescaled_with_fits_and_bands(indiv_df, lam, dE, a, b, c, lam_bs, dE_bs, a_bs, b_bs, c_bs, savepath="figs/Figure2.2.pdf")`

**Figure 2.2:** Individual MLE fits with bootstrap bands

**Parameters:** Same structure as `plot_rescaled_with_fits_and_bands` but using individual MLE results

**Returns:** `(fig, ax)`

---

### `plot_simultaneous_fit_with_bands(data_dict, params, errors, boot_lb, boot_dE, boot_a, boot_b, boot_c, savepath="figs/Figure3.1.pdf")`

**Figure 3.1:** Simultaneous MLE fit with bootstrap bands

**Parameters:**
- `data_dict`: E₀ → measurements
- `params` (dict): Fitted parameters from `fit_simultaneous_all_energies()`
- `errors` (dict): Parameter errors
- `boot_lb, boot_dE, boot_a, boot_b, boot_c`: Bootstrap arrays
- `savepath`: Output path

**Returns:** `(fig, ax)`

---

### `plot_parameter_comparison(ls_params, ls_errors, indiv_params, indiv_errors, sim_params, sim_errors, savepath="figs/Figure3.2.pdf")`

**Figure 3.2:** Parameter comparison across methods (multi-y-axis)

**Parameters:**
- `ls_params, ls_errors` (dict): Sample LS results
- `indiv_params, indiv_errors` (dict): Individual MLE results
- `sim_params, sim_errors` (dict): Simultaneous MLE results
- `savepath`: Output path

**Dict format:** Keys = `['lb', 'dE', 'a', 'b', 'c']`, values = floats

**Returns:** `(fig, ax_base)`

**Features:**
- Parameters on x-axis
- Each parameter has independent y-axis scale
- Methods shown as different colors/markers

---

### `plot_bootstrap_histograms(boot_ls, boot_ind, boot_sim, savepath="figs/Figure4.1.pdf")`

**Figure 4.1:** Bootstrap distribution histograms (5 panels)

**Parameters:**
- `boot_ls, boot_ind, boot_sim` (dict): Bootstrap results (from `bootstrap_all_methods()`)
- `savepath`: Output path

**Returns:** `(fig, axes)`

**Layout:** 2×3 grid (top-right panel hidden), one panel per parameter

---

### `plot_bootstrap_comparison(ls_params, ls_errors, indiv_params, indiv_errors, sim_params, sim_errors, boot_ls, boot_ind, boot_sim, savepath="figs/Figure4.2.pdf")`

**Figure 4.2:** Original vs bootstrap estimates

**Parameters:**
- Original estimates and errors (6 dicts as in `plot_parameter_comparison`)
- Bootstrap results (3 dicts)
- `savepath`: Output path

**Returns:** `(fig, ax_base)`

**Plots:**
- Circles: Original estimates with Hessian errors
- Triangles: Bootstrap means with bootstrap std

---

## Type Hints Summary

For reference, here are the primary data structures:

**DataFrames:**
```python
# From compute_sample_stats()
stats_df: pd.DataFrame
# Columns: ['E0', 'mean', 'mean_err', 'std', 'std_err', 'n']

# From fit_individual_energies()
indiv_df: pd.DataFrame
# Columns: ['E0', 'mu', 'mu_err', 'sigma', 'sigma_err']
```

**Dictionaries:**
```python
# Data
data_dict: Dict[float, np.ndarray]  # E₀ → measurements

# Parameters/Errors
params: Dict[str, float]  # Keys: ['lb', 'dE', 'a', 'b', 'c']

# Bootstrap results
boot_ls: Dict[str, np.ndarray]  # Keys: ['lb', 'dE', 'a', 'b', 'c']
                                # Values: arrays of shape (n_bootstrap,)

# Convergence
convergence: Dict[str, np.ndarray]  # Keys: ['ls_mean', 'ls_width', ...]
                                     # Values: bool arrays (n_bootstrap,)
```

---

**See Also:**
- [Usage Guide](usage.md) - Practical examples
- [Statistical Methods](methods.md) - Mathematical details
