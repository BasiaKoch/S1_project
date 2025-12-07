# Statistical Methods

This document explains the mathematical and statistical methodology underlying the three estimation approaches implemented in this package.

## Table of Contents

1. [Physical Model](#physical-model)
2. [Estimation Strategies](#estimation-strategies)
3. [Bootstrap Methodology](#bootstrap-methodology)
4. [Error Estimation](#error-estimation)
5. [Mathematical Formulas](#mathematical-formulas)

---

## Physical Model

### Detector Response Model

The photon detector is calibrated at seven fixed laser energies E₀ ∈ {20, 30, 40, 50, 60, 70, 80} GeV. At each energy point, N = 1000 measurements are recorded.

**Fundamental Assumption:** The detector response E at each true energy E₀ follows a Gaussian distribution:

```
E | E₀ ~ N(μ_E, σ²_E)
```

where μ_E and σ_E depend on E₀ through parametric models.

### Mean Response Model

The expected detector response is a linear function of the true energy:

```
μ_E = λ·E₀ + Δ
```

**Parameters:**
- **λ** (dimensionless): Energy scale factor
  - λ = 1: Perfect calibration
  - λ > 1: Detector overestimates energy
  - λ < 1: Detector underestimates energy

- **Δ** (GeV): Fixed energy offset
  - Represents systematic bias independent of E₀

### Resolution Model

The energy resolution follows the canonical calorimeter resolution formula:

```
(σ_E / E₀)² = (a/√E₀)² + (b/E₀)² + c²
```

Equivalently:
```
σ_E = E₀ · √[(a/√E₀)² + (b/E₀)² + c²]
```

**Parameters:**

1. **a** (√GeV): **Stochastic term**
   - Scales as 1/√E₀
   - Physical origin: Poisson fluctuations in photon number
   - Dominates at low energies

2. **b** (GeV): **Noise term**
   - Scales as 1/E₀
   - Physical origin: Electronic noise (constant in energy units)
   - Dominates at very low energies

3. **c** (dimensionless): **Constant term**
   - Energy-independent relative resolution
   - Physical origin: Intrinsic detector inhomogeneities, shower containment
   - Dominates at high energies

**Quadrature Sum:** The three contributions add in quadrature because they represent independent uncertainty sources.

---

## Estimation Strategies

All three methods aim to estimate θ = {λ, Δ, a, b, c} from the calibration data.

### 1. Sample-based Least Squares (Two-Stage Indirect)

**Stage 1: Summary Statistics**

At each E₀, compute:
```
μ̂(E₀) = (1/N) Σᵢ Eᵢ                    [Sample mean]
σ̂(E₀) = √[(1/(N-1)) Σᵢ (Eᵢ - μ̂)²]     [Sample std, unbiased]
```

Standard errors:
```
SE(μ̂) = σ̂ / √N                         [Standard error on mean]
SE(σ̂) = σ̂ / √[2(N-1)]                  [For Gaussian data]
```

**Stage 2: Weighted Least Squares**

Minimize χ² to fit model parameters:

*Mean model:*
```
χ²_mean = Σₑ₀ [(μ̂(E₀) - (λ·E₀ + Δ))² / SE(μ̂)²]
```

*Width model:*
```
χ²_width = Σₑ₀ [(σ̂(E₀) - σ_model(E₀; a,b,c))² / SE(σ̂)²]
```

**Advantages:**
- Fast and simple
- Closed-form solution for mean model
- Easy to understand

**Disadvantages:**
- Compresses 1000 measurements → 2 numbers per E₀
- Information loss: Only 7 data points to constrain 5 parameters
- Assumes independence of μ̂ and σ̂ (violated in small samples)
- Width model is nonlinear → no closed-form solution

---

### 2. Individual MLE + Least Squares (Two-Stage Indirect)

**Stage 1: Maximum Likelihood at Each E₀**

For data {E₁, E₂, ..., Eₙ} at fixed E₀, maximize the likelihood:

```
L(μ, σ) = ∏ᵢ f(Eᵢ | μ, σ)
        = ∏ᵢ (1/σ√2π) exp[-(Eᵢ - μ)²/(2σ²)]
```

Equivalently, minimize negative log-likelihood:
```
NLL(μ, σ) = -Σᵢ log f(Eᵢ | μ, σ)
          = N·log(σ) + (1/2σ²)Σᵢ(Eᵢ - μ)² + const
```

**MLE Solutions (for Gaussian):**
```
μ̂_MLE = (1/N) Σᵢ Eᵢ         [Exactly the sample mean!]
σ̂_MLE = √[(1/N) Σᵢ(Eᵢ - μ̂)²]  [Maximum likelihood std]
```

Error estimates from Hessian:
```
Var(μ̂_MLE) = σ² / N
Var(σ̂_MLE) ≈ σ² / (2N)       [Asymptotic]
```

**Stage 2:** Same weighted least squares as method 1.

---

### 3. Simultaneous MLE (Direct)

**Single-Stage Global Optimization**

Construct the full likelihood using all N·K measurements (K = 7 energy points):

```
L(λ, Δ, a, b, c) = ∏_{E₀} ∏ⱼ f(Eⱼ | μ_E(E₀), σ_E(E₀))
```

where:
```
μ_E(E₀) = λ·E₀ + Δ
σ_E(E₀) = E₀·√[(a/√E₀)² + (b/E₀)² + c²]
```

**Negative Log-Likelihood:**
```
NLL(λ, Δ, a, b, c) = -ΣE₀ Σⱼ log[(1/σ_E√2π) exp(-(Eⱼ - μ_E)²/(2σ_E²))]
                   = ΣE₀ [N·log(σ_E) + (1/2σ_E²)Σⱼ(Eⱼ - μ_E)²] + const
```

**Optimization:** Use iminuit to minimize NLL with respect to all 5 parameters simultaneously.

**Constraints:** Enforce a, b, c > 0 for physical interpretability.

---

## Bootstrap Methodology

### Non-Parametric Bootstrap

**Goal:** Estimate the sampling distribution of parameter estimates without making distributional assumptions.

**Procedure:**

1. **Stratified Resampling:**
   ```
   For b = 1 to B (B = 2500):
       For each E₀:
           Draw N samples with replacement from original data at that E₀
       Combine into bootstrap dataset
       Re-run entire estimation procedure
       Store θ̂⁽ᵇ⁾ = {λ̂, Δ̂, â, b̂, ĉ}
   ```

2. **Why Stratified?**
   - Preserves the experimental design (7 fixed energy points)
   - Respects independence within E₀ groups
   - More appropriate than global resampling for this controlled setup

3. **Empirical Distribution:**
   - The B bootstrap estimates {θ̂⁽¹⁾, θ̂⁽²⁾, ..., θ̂⁽ᴮ⁾} approximate the sampling distribution

4. **Confidence Intervals:**
   - **Percentile method:** 68% CI = [16th percentile, 84th percentile]
   - Corresponds to ±1σ for approximately normal distributions
   - Non-parametric: No Gaussian assumption required

### Bootstrap Confidence Bands

For visualizing fitted curves:

1. Evaluate model at grid points: E₀ ∈ [20, 80] GeV
2. For each E₀ value, compute model predictions using all B bootstrap parameter sets
3. At each E₀, extract 16th and 84th percentiles across bootstrap replicates
4. Plot as shaded band around central fit

**Interpretation:**
- Band represents ±1σ uncertainty in the fitted curve
- Accounts for parameter estimation uncertainty
- Wider at edges due to extrapolation uncertainty

---

## Error Estimation

### Hessian-based Errors (Asymptotic)

For MLE and weighted LS, parameter errors come from the inverse Hessian:

```
Cov(θ̂) = H⁻¹
```

where H is the Hessian matrix:
```
H_ij = ∂²NLL/∂θᵢ∂θⱼ
```

**Standard errors:**
```
SE(θ̂ᵢ) = √[Cov(θ̂)]_ii
```

**Assumptions:**
- Large sample size (asymptotic normality)
- Model is correct
- Parameters are well-separated from boundaries

**Advantages:**
- Fast (computed automatically by iminuit)
- Provides correlation matrix

**Disadvantages:**
- Assumes normality of θ̂
- Unreliable near boundaries or with degeneracy

### Bootstrap Errors (Empirical)

Standard deviation of bootstrap distribution:

```
SE_boot(θ̂) = √[(1/(B-1)) Σᵇ(θ̂⁽ᵇ⁾ - θ̄)²]
```

where θ̄ = (1/B) Σᵇ θ̂⁽ᵇ⁾


### Comparison: Hessian vs Bootstrap

For the **simultaneous MLE** method:
- Hessian and bootstrap errors typically agree within ~10%
- Indicates parameter estimates are well-behaved

For **two-stage methods**:
- Bootstrap reveals severe degeneracy in (b, c)
- Hessian errors underestimate true uncertainty
- Bootstrap distributions are bimodal or boundary-dominated
- Mean ± SD is misleading summary


---

## Mathematical Formulas

### Sample Statistics

Given N measurements {E₁, ..., Eₙ} at energy E₀:

**Sample mean:**
```
μ̂ = (1/N) Σᵢ₌₁ᴺ Eᵢ
```

**Sample variance (unbiased):**
```
s² = (1/(N-1)) Σᵢ₌₁ᴺ (Eᵢ - μ̂)²
```

**Sample standard deviation:**
```
s = √s²
```

**Standard error on mean:**
```
SE(μ̂) = s / √N
```

**Standard error on std (for Gaussian data):**
```
SE(s) = s / √[2(N-1)]
```

### Weighted Least Squares

Minimize:
```
χ² = Σᵢ wᵢ(yᵢ - f(xᵢ; θ))²
```

where weights:
```
wᵢ = 1 / σᵢ²
```

**For linear model** y = ax + b:

```
a = (Σw·Σwxy - Σwx·Σwy) / (Σw·Σwx² - (Σwx)²)
b = (Σwy·Σwx² - Σwx·Σwxy) / (Σw·Σwx² - (Σwx)²)

Var(a) = Σw / (Σw·Σwx² - (Σwx)²)
Var(b) = Σwx² / (Σw·Σwx² - (Σwx)²)
```

### Maximum Likelihood (Gaussian)

**Likelihood for single observation:**
```
f(E | μ, σ) = (1/σ√2π) exp[-(E - μ)²/(2σ²)]
```

**Log-likelihood for N observations:**
```
log L(μ, σ) = -N·log(σ√2π) - (1/2σ²)Σᵢ(Eᵢ - μ)²
```

**Negative log-likelihood (to minimize):**
```
NLL(μ, σ) = N·log(σ) + (1/2σ²)Σᵢ(Eᵢ - μ)² + const
```

**MLE solutions:**
```
μ̂ = (1/N)ΣEᵢ
σ̂² = (1/N)Σ(Eᵢ - μ̂)²
```

### Cramér-Rao Lower Bound

For unbiased estimator θ̂:

```
Var(θ̂) ≥ [I(θ)]⁻¹
```

where I(θ) is the Fisher information:
```
I(θ) = -E[∂²log L / ∂θ²]
```

**MLE achieves this bound asymptotically**, making it the minimum variance unbiased estimator (MVUE) for large samples.

---

## References

1. **Cowan, G.** (1998). *Statistical Data Analysis*. Oxford University Press.
   - Chapter 7: Parameter Estimation
   - Chapter 11: Hypothesis Testing

2. **James, F.** (2006). *Statistical Methods in Experimental Physics* (2nd ed.).
   - Section 8.5: Maximum Likelihood Method
   - Section 11.4: Bootstrap Methods

3. **Efron, B., & Tibshirani, R.** (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
   - Chapter 6: Bootstrap Confidence Intervals

4. **PDG** (Particle Data Group). (2024). *Review of Particle Physics*.
   - Section 39: Statistics
   - Calorimeter resolution formula (experimental physics standard)

5. **S1 Lecture Notes** (2025/26). MPhil DIS Statistical Methods.
   - Matt Kenzie, University of Cambridge
