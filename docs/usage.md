# Usage Guide

This guide provides detailed examples for using the `s1_sol` package to analyze photon detector calibration data.

## Table of Contents

1. [Loading Data](#loading-data)
2. [Sample-based Analysis](#sample-based-analysis)
3. [Individual MLE Analysis](#individual-mle-analysis)
4. [Simultaneous MLE Analysis](#simultaneous-mle-analysis)
5. [Bootstrap Analysis](#bootstrap-analysis)
6. [Generating Figures](#generating-figures)
7. [Saving Results](#saving-results)

---

## Loading Data

### Basic Data Loading

```python
from s1_sol.data_loader import load_sample_data

# Load the calibration data
df, data_dict, e0_values = load_sample_data('sample.csv')

# Inspect the data
print(f"Total measurements: {len(df)}")
print(f"Energy points: {e0_values}")
print(f"Measurements per energy: {len(data_dict[20])}")
```

**Returns:**
- `df`: pandas DataFrame with columns `['E_true', 'E_rec']`
- `data_dict`: Dictionary mapping E₀ → array of measurements
- `e0_values`: Array of unique energy points [20, 30, ..., 80]

### Data Structure

```python
# Access measurements at specific energy
e0 = 50  # GeV
measurements_at_50 = data_dict[50]
print(f"Shape: {measurements_at_50.shape}")  # (1000,)

# Compute residuals manually if needed
residuals = df['E_rec'] - df['E_true']
```

---

## Sample-based Analysis

### Step 1: Compute Sample Statistics

```python
from s1_sol.statistics import compute_sample_stats

# Calculate mean, std, and their errors at each E₀
stats_df = compute_sample_stats(data_dict)

print(stats_df)
```

**Output DataFrame:**
| E0 | mean | mean_err | std | std_err | n |
|----|------|----------|-----|---------|---|
| 20 | 22.26 | 0.072 | 2.27 | 0.051 | 1000 |
| ... | ... | ... | ... | ... | ... |

### Step 2: Fit Mean Model

```python
from s1_sol.statistics import fit_mean_model_least_squares

# Fit: μ_E = λ·E₀ + Δ
lambda_fit, delta_fit, lambda_err, delta_err, valid = fit_mean_model_least_squares(
    stats_df["E0"].values,
    stats_df["mean"].values,
    stats_df["mean_err"].values
)

print(f"λ = {lambda_fit:.5f} ± {lambda_err:.5f}")
print(f"Δ = {delta_fit:.5f} ± {delta_err:.5f}")
print(f"Fit converged: {valid}")
```

### Step 3: Fit Width Model

```python
from s1_sol.statistics import fit_width_model_least_squares

# Fit: σ_E = E₀√[(a/√E₀)² + (b/E₀)² + c²]
a, b, c, a_err, b_err, c_err, valid = fit_width_model_least_squares(
    stats_df["E0"].values,
    stats_df["std"].values,
    stats_df["std_err"].values
)

print(f"a = {a:.5f} ± {a_err:.5f}")
print(f"b = {b:.5f} ± {b_err:.5f}")
print(f"c = {c:.5f} ± {c_err:.5f}")
```

---

## Individual MLE Analysis

### Step 1: Fit Each Energy Point

```python
from s1_sol.fitting import fit_individual_energies

# Perform unbinned Gaussian MLE at each E₀
indiv_df = fit_individual_energies(data_dict)

print(indiv_df)
```

**Output DataFrame:**
| E0 | mu | mu_err | sigma | sigma_err |
|----|-----|--------|-------|-----------|
| 20 | 22.26 | 0.072 | 2.27 | 0.051 |
| ... | ... | ... | ... | ... |

### Step 2: Fit Trends

```python
from s1_sol.statistics import fit_mean_model_least_squares, fit_width_model_least_squares

# Same as sample-based method, but using MLE results
lambda_indiv, delta_indiv, *_, valid = fit_mean_model_least_squares(
    indiv_df['E0'].values,
    indiv_df['mu'].values,
    indiv_df['mu_err'].values
)

a_indiv, b_indiv, c_indiv, *_, valid = fit_width_model_least_squares(
    indiv_df['E0'].values,
    indiv_df['sigma'].values,
    indiv_df['sigma_err'].values
)
```

**Note:** For normally distributed data, this produces nearly identical results to sample-based method.

---

## Simultaneous MLE Analysis

### Direct Fitting (Recommended)

```python
from s1_sol.fitting import fit_simultaneous_all_energies

# Fit all 5 parameters directly using all 7000 measurements
params, errors, minuit_obj = fit_simultaneous_all_energies(data_dict)

print("Simultaneous MLE Results:")
for param in ['lb', 'dE', 'a', 'b', 'c']:
    print(f"{param} = {params[param]:.5f} ± {errors[param]:.5f}")

# Check fit quality
print(f"\nFit valid: {minuit_obj.valid}")
print(f"Fit accurate: {minuit_obj.accurate}")
```

### Custom Initial Values

```python
# Provide starting values for optimization
initial = {
    'lb': 1.0,
    'dE': 2.0,
    'a': 0.3,
    'b': 1.5,
    'c': 0.04
}

params, errors, m = fit_simultaneous_all_energies(data_dict, initial_params=initial)
```

---

## Bootstrap Analysis

### Running Bootstrap

```python
from s1_sol.bootstrap import bootstrap_all_methods

# Bootstrap all three methods simultaneously
boot_ls, boot_ind, boot_sim, convergence = bootstrap_all_methods(
    data_dict,
    n_bootstrap=2500,
    seed=123,
    show_progress=True
)
```

**Progress output:**
```
Bootstrap (all methods): 100%|██████████| 2500/2500 [06:30<00:00,  6.41it/s]

======================================================================
BOOTSTRAP CONVERGENCE SUMMARY
======================================================================
Sample LS (mean):      2500/2500 converged (0 failed, 0.00%)
Sample LS (width):     2494/2500 converged (6 failed, 0.24%)
Individual MLE (mean): 2500/2500 converged (0 failed, 0.00%)
Individual MLE (width):2489/2500 converged (11 failed, 0.44%)
Simultaneous MLE:      2495/2500 converged (5 failed, 0.20%)

Overall: 12478/12500 fits converged (0.18% failure rate)
======================================================================
```

### Accessing Bootstrap Results

```python
# Each boot_* is a dictionary with keys: ['lb', 'dE', 'a', 'b', 'c']

# Get bootstrap distributions
lambda_bootstrap = boot_sim['lb']  # Array of 2500 values
print(f"Bootstrap mean: {lambda_bootstrap.mean():.5f}")
print(f"Bootstrap std:  {lambda_bootstrap.std():.5f}")

# Compute percentiles
import numpy as np
ci_lower = np.percentile(lambda_bootstrap, 16)
ci_upper = np.percentile(lambda_bootstrap, 84)
print(f"68% CI: [{ci_lower:.5f}, {ci_upper:.5f}]")
```

### Convergence Analysis

```python
# Check which bootstrap samples failed
failed_sim = ~convergence['sim_mle']
print(f"Failed simultaneous fits: {failed_sim.sum()}")

# Analyze failed samples
if failed_sim.any():
    print("Failed sample indices:", np.where(failed_sim)[0])
```

---

## Generating Figures

### Figure 1.1: Total Residual Distribution

```python
from s1_sol.plotting import plot_residuals_total

fig, ax = plot_residuals_total(df)
fig.savefig('figs/Figure1.1.pdf')
```

### Figure 1.4: Sample LS with Bootstrap Bands

```python
from s1_sol.plotting import plot_rescaled_with_fits_and_bands

fig, ax = plot_rescaled_with_fits_and_bands(
    stats_df,
    lambda_fit, delta_fit, a, b, c,           # Central values
    boot_ls['lb'], boot_ls['dE'],             # Bootstrap distributions
    boot_ls['a'], boot_ls['b'], boot_ls['c'],
    savepath='figs/Figure1.4.pdf'
)
```

### Figure 3.2: Parameter Comparison

```python
from s1_sol.plotting import plot_parameter_comparison

# Prepare dictionaries
ls_params = {'lb': lambda_fit, 'dE': delta_fit, 'a': a, 'b': b, 'c': c}
ls_errors = {'lb': lambda_err, 'dE': delta_err, 'a': a_err, 'b': b_err, 'c': c_err}

# Similar for indiv_params, indiv_errors, sim_params, sim_errors

fig, ax = plot_parameter_comparison(
    ls_params, ls_errors,
    indiv_params, indiv_errors,
    sim_params, sim_errors,
    savepath='figs/Figure3.2.pdf'
)
```

### Figure 4.1: Bootstrap Histograms

```python
from s1_sol.plotting import plot_bootstrap_histograms

fig, axes = plot_bootstrap_histograms(
    boot_ls, boot_ind, boot_sim,
    savepath='figs/Figure4.1.pdf'
)
```

---

## Saving Results

### To JSON Format

```python
import json

results = {
    "sample_ests": {
        "values": {"lb": lambda_fit, "dE": delta_fit, "a": a, "b": b, "c": c},
        "errors": {"lb": lambda_err, "dE": delta_err, "a": a_err, "b": b_err, "c": c_err}
    },
    "individual_fits": {
        "values": {"lb": lambda_indiv, ...},
        "errors": {"lb": lambda_err_indiv, ...}
    },
    "simultaneous_fit": {
        "values": params,
        "errors": errors
    }
}

with open('results.json', 'w') as f:
    json.dump(results, f, indent=2)
```

### Reading Results

```python
with open('results.json', 'r') as f:
    results = json.load(f)

# Access values
sim_lambda = results['simultaneous_fit']['values']['lb']
sim_lambda_err = results['simultaneous_fit']['errors']['lb']
```

---

## Complete Workflow Example

```python
# 1. Load data
from s1_sol.data_loader import load_sample_data
df, data_dict, e0_values = load_sample_data('sample.csv')

# 2. Sample-based analysis
from s1_sol.statistics import compute_sample_stats, fit_mean_model_least_squares, fit_width_model_least_squares
stats_df = compute_sample_stats(data_dict)
lambda_samp, delta_samp, *_, _ = fit_mean_model_least_squares(
    stats_df["E0"], stats_df["mean"], stats_df["mean_err"]
)
a_samp, b_samp, c_samp, *_, _ = fit_width_model_least_squares(
    stats_df["E0"], stats_df["std"], stats_df["std_err"]
)

# 3. Individual MLE
from s1_sol.fitting import fit_individual_energies
indiv_df = fit_individual_energies(data_dict)
lambda_indiv, delta_indiv, *_, _ = fit_mean_model_least_squares(
    indiv_df['E0'], indiv_df['mu'], indiv_df['mu_err']
)
a_indiv, b_indiv, c_indiv, *_, _ = fit_width_model_least_squares(
    indiv_df['E0'], indiv_df['sigma'], indiv_df['sigma_err']
)

# 4. Simultaneous MLE
from s1_sol.fitting import fit_simultaneous_all_energies
sim_params, sim_errors, m = fit_simultaneous_all_energies(data_dict)

# 5. Bootstrap
from s1_sol.bootstrap import bootstrap_all_methods
boot_ls, boot_ind, boot_sim, conv = bootstrap_all_methods(data_dict, n_bootstrap=2500)

# 6. Generate all figures
from s1_sol.plotting import *
# ... (call each plotting function)

# 7. Save results
import json
# ... (build results dict and save)
```

---

**See Also:**
- [Statistical Methods](methods.md) - Mathematical background
- [API Reference](api.md) - Function signatures
