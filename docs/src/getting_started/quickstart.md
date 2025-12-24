# Quick Start Guide

This guide demonstrates the core functionality of StatisticalLearningGenetics.jl
through practical examples.

## Basic Usage

### Loading the Package

```julia
using StatisticalLearningGenetics
using Random
Random.seed!(42)  # For reproducibility
```

## Linear Regression

### Ordinary Least Squares

```julia
# Generate data
n, p = 100, 5
X = [ones(n) randn(n, p-1)]  # Include intercept
β_true = [10.0, 2.0, -1.5, 0.5, 1.0]
y = X * β_true + 0.5 * randn(n)

# Fit OLS
result = fit(OrdinaryLeastSquares, X, y)

# Access results
println("Coefficients: ", result.β)
println("R²: ", result.r_squared)
println("Residual SE: ", result.σ)
```

### Ridge Regression

```julia
# Fit ridge regression with penalty λ
result = fit(RidgeRegression, X, y; λ=0.1)
println("Ridge coefficients: ", result.β)
```

## Mixed Models

### Simulating Data

```julia
# Simulate mixed model data
data = simulate_mixed_model_data(100, 3, 20;
    σ²_u = 1.0,  # Random effect variance
    σ²_e = 0.5,  # Residual variance
    seed = 42
)

println("True σ²_u: ", data.σ²_u)
println("True σ²_e: ", data.σ²_e)
```

### BLUP

```julia
# Compute BLUP
A = Matrix{Float64}(I(20))  # Identity relationship matrix
result = blup(data.y, data.X, data.Z, A, data.σ²_u, data.σ²_e)

println("Fixed effects (BLUE): ", result.β)
println("Correlation with true u: ", cor(result.u, data.u))
```

### Variance Component Estimation

```julia
# REML estimation
reml_result = reml_lmm(data.y, data.X, data.Z; max_iter=100)

println("Estimated σ²_u: ", reml_result.variance_components[1])
println("Estimated σ²_e: ", reml_result.variance_components[2])
```

## Quantitative Genetics

### Pedigree and Relationship Matrix

```julia
# Create a pedigree
ped = Pedigree(
    ["S1", "S2", "D1", "D2", "O1", "O2", "O3"],
    [nothing, nothing, nothing, nothing, "S1", "S1", "S2"],
    [nothing, nothing, nothing, nothing, "D1", "D2", "D1"]
)

# Compute numerator relationship matrix
A = numerator_relationship_matrix(ped)
println("Relationship matrix:")
display(A)
```

### Heritability Estimation

```julia
# Simulate sire model data
sires = repeat(1:10, inner=20)  # 10 sires, 20 offspring each
y_sire = randn(200) .+ 0.5 .* randn(10)[sires]

result = anova_sire_model(y_sire, sires)
println("Estimated heritability: ", result.h²)
```

## Genomic Selection

### Simulate Genomic Data

```julia
# Simulate training and test data
data = simulate_genomic_prediction_data(
    400,    # Training samples
    100,    # Test samples
    5000,   # Markers
    n_qtl = 100,  # True QTL
    h² = 0.5,     # Heritability
    seed = 42
)
```

### GBLUP

```julia
# Fit GBLUP
gblup_result = fit(GBLUP, data.y_train, data.M_train)

# Predict test set
pred = predict_gblup(data.y_train, data.M_train, data.M_test)
accuracy = cor(pred, data.y_test)
println("GBLUP prediction accuracy: ", round(accuracy, digits=3))
```

### BayesA

```julia
# Fit BayesA
bayesa_result = fit(BayesA, data.y_train, data.M_train;
    niter = 5000,
    burnin = 1000
)

# Posterior mean of marker effects
β_post = mean(bayesa_result.β_samples, dims=1)
```

### Cross-Validation

```julia
# 5-fold cross-validation
cv_result = kfold_cv(GBLUP, data.y_train, data.M_train; k=5)

println("CV correlation: ", round(cv_result.correlation, digits=3))
println("CV MSE: ", round(cv_result.mse, digits=3))
println("Fold accuracies: ", round.(cv_result.fold_correlations, digits=3))
```

## MCMC Methods

### Gibbs Sampling for Linear Regression

```julia
# Bayesian linear regression
result = gibbs_linear_regression(y, X;
    niter = 10000,
    burnin = 2000,
    thin = 2
)

# Posterior summary
println("Posterior means: ", mean(result.β_samples, dims=1))
println("Posterior σ² mean: ", mean(result.σ²_samples))
```

### MCMC Diagnostics

```julia
# Effective sample size
ess = effective_sample_size(result.σ²_samples)
println("ESS for σ²: ", round(ess, digits=0))

# Geweke test
geweke = geweke_test(result.σ²_samples)
println("Geweke z-score: ", round(geweke.z, digits=2))
println("Geweke p-value: ", round(geweke.p_value, digits=3))
```

## Bayesian Variance Components

```julia
# Bayesian estimation of variance components
bayes_vc = gibbs_variance_components(
    data.y, data.X, data.Z;
    niter = 10000,
    burnin = 2000
)

# Posterior heritability
h2_post = posterior_heritability(bayes_vc)
println("Posterior mean h²: ", round(h2_post.mean, digits=3))
println("95% HPD: [", round(h2_post.hpd_lower, digits=3), ", ",
        round(h2_post.hpd_upper, digits=3), "]")
```

## Utilities

### Data Simulation

```julia
# Simulate complete dataset
phenotypes = simulate_phenotypes(500;
    h² = 0.4,
    n_qtl = 50,
    seed = 42
)

println("Realized heritability: ", round(phenotypes.realized_h², digits=3))
```

### I/O Operations

```julia
# Read pedigree from file
# ped = read_pedigree("data/pedigree.csv")

# Read genotypes
# geno = read_genotypes("data/genotypes.txt")

# Write results
# write_breeding_values("output/ebv.txt", ids, ebv)
```

## Next Steps

- See the [User Guide](../guide/linear_models.md) for detailed explanations
- Explore [Tutorials](../tutorials/regression.md) for worked examples
- Check the [API Reference](../api/core.md) for complete function documentation

