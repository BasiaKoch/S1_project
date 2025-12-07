# S1 Coursework: Photon Detector Calibration Analysis

**Author:** Barbara Koch (bk489@cam.ac.uk)
**Course:** MPhil Data Intensive Science, Statistical Methods (S1)
**Academic Year:** 2025/26

## Overview

This project implements three complementary statistical methods to estimate the performance parameters of a photon detector using calibration data. The detector was tested at seven fixed laser energies (20-80 GeV) with 1000 measurements at each energy point.

**Key Features:**
- Three estimation strategies: Sample-based Least Squares, Individual MLE, and Simultaneous MLE
- Non-parametric bootstrap uncertainty quantification (2500 replicates)
- Comprehensive visualization pipeline (10 publication-quality figures)
- Convergence tracking and diagnostics
- Fully pip-installable package structure

## Quick Start

### Installation

```bash
# Clone the repository
cd S1_coursework

# Install in editable mode
pip install -e .
```

### Running the Analysis

```bash
# Navigate to notebooks directory
cd notebooks

# Run the solution notebook
jupyter notebook solution.ipynb
```

**Outputs:**
- `results.json` - Parameter estimates and uncertainties
- `figs/Figure*.pdf` - 10 diagnostic and comparison plots

### Basic Usage

```python
from s1_sol.data_loader import load_sample_data
from s1_sol.fitting import fit_simultaneous_all_energies

# Load data
df, data_dict, e0_values = load_sample_data('sample.csv')

# Fit all parameters simultaneously
params, errors, minuit_obj = fit_simultaneous_all_energies(data_dict)

print(f"λ = {params['lb']:.4f} ± {errors['lb']:.4f}")
print(f"Δ = {params['dE']:.4f} ± {errors['dE']:.4f}")
```

## Project Structure

```
S1_coursework/
├── README.md                  # This file
├── pyproject.toml            # Package configuration
├── sample.csv                # Calibration data (student-specific)
├── results.json              # Output: parameter estimates
├── notebooks/
│   ├── solution.ipynb        # Main analysis notebook
│   └── instructions.ipynb    # Assignment specification
├── figs/                     # Output: all figures
│   ├── Figure1.1.pdf
│   ├── Figure1.2.pdf
│   └── ...
├── docs/                     # Documentation
│   ├── usage.md             # Detailed usage guide
│   ├── methods.md           # Statistical methodology
│   └── api.md               # API reference
└── s1_sol/                   # Main package
    ├── __init__.py
    ├── data_loader.py       # Data loading utilities
    ├── models.py            # Detector response models
    ├── statistics.py        # Sample statistics & LS fitting
    ├── fitting.py           # MLE fitting functions
    ├── bootstrap.py         # Bootstrap implementation
    └── plotting.py          # Visualization functions
```

## Physical Model

The detector response is modeled as Gaussian at each true energy E₀:

**Mean Response:**
```
μ_E = λ·E₀ + Δ
```
- λ: Energy scale factor
- Δ: Fixed offset bias

**Energy Resolution:**
```
(σ_E/E₀)² = (a/√E₀)² + (b/E₀)² + c²
```
- a: Stochastic term (Poisson fluctuations)
- b: Noise term (electronic noise)
- c: Constant term (intrinsic resolution)

## Three Estimation Methods

### 1. Sample-based Least Squares
- Compute sample mean/std at each E₀
- Fit trends using weighted least squares
- **Fast but loses information**

### 2. Individual MLE + Least Squares
- Unbinned Gaussian MLE at each E₀
- Fit trends using weighted least squares
- **Mathematically equivalent to method 1 for normal data**

### 3. Simultaneous MLE (Recommended)
- Direct likelihood fit using all 7000 measurements
- Maximizes full likelihood: L(λ,Δ,a,b,c) = ∏∏ f(E_j | μ_E, σ_E)
- **Optimal: Uses all data, avoids information loss**

## Key Findings

**All three methods agree on point estimates** (λ, Δ, a, b, c match to 3+ decimal places), but **bootstrap analysis reveals critical differences**:

- **Simultaneous MLE:** Stable, unimodal distributions for all parameters
- **Two-stage methods:** Severe degeneracy in b and c parameters
  - ~78% of bootstrap samples collapse to b ≈ 0
  - Bimodal distributions indicate non-identifiability
  - Structural limitation: 1000 measurements → 2 statistics per E₀

**Conclusion:** Simultaneous MLE is essential for this calibration problem.

## Documentation

- **[Usage Guide](docs/usage.md)** - Detailed examples and workflows
- **[Statistical Methods](docs/methods.md)** - Mathematical background
- **[API Reference](docs/api.md)** - Function documentation


## Results Format

The `results.json` file contains estimates from all three methods:

```json
{
  "sample_ests": {
    "values": {"lb": 1.0088, "dE": 2.0775, "a": 0.2877, "b": 1.6488, "c": 0.0433},
    "errors": {"lb": 0.0020, "dE": 0.0889, "a": 0.0812, "b": 0.2644, "c": 0.0062}
  },
  "individual_fits": { ... },
  "simultaneous_fit": { ... }
}
```

## Figures Generated

| Figure | Description |
|--------|-------------|
| 1.1 | Total residual distribution (E - E₀) |
| 1.2 | Residuals by energy (overlaid histograms) |
| 1.3 | Sample means and std devs vs E₀ |
| 1.4 | Sample LS fits with bootstrap bands |
| 2.1 | Individual MLE fits overlaid on data |
| 2.2 | Individual MLE fits with bootstrap bands |
| 3.1 | Simultaneous MLE fit with bootstrap bands |
| 3.2 | Parameter comparison across methods |
| 4.1 | Bootstrap distributions (histograms) |
| 4.2 | Original vs bootstrap estimates |

## Testing

The project includes convergence tracking for bootstrap replicates:

```bash
cd notebooks
jupyter notebook solution.ipynb
# Run bootstrap cell - convergence summary printed automatically
```

Expected: <1% failure rate across 12,500 total fits (2500 bootstrap × 5 methods)


## Acknowledgments

- Course instructor: Matt Kenzie
- Statistical methods based on S1 lecture notes
- Bootstrap methodology follows non-parametric resampling principles

## Contact

Barbara Koch - bk489@cam.ac.uk

---

**Last Updated:** December 2025
