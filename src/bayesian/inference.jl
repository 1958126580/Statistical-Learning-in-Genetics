# =============================================================================
# inference.jl - Core Bayesian inference algorithms
# =============================================================================
#
# This module provides high-level Bayesian inference functions that combine
# priors with likelihoods to perform posterior inference. These serve as
# building blocks for more complex genetic models.
#
# Author: StatisticalLearningGenetics Development Team
# Reference: Sorensen & Gianola (2019), Chapters 3-4
# =============================================================================

using LinearAlgebra
using Random

# =============================================================================
# Bayesian Linear Regression
# =============================================================================

"""
    bayesian_linear_regression(y::AbstractVector, X::AbstractMatrix;
                               prior_β::Union{NormalPrior, Nothing}=nothing,
                               prior_σ²::Union{ScaledInverseChiSquaredPrior, Nothing}=nothing,
                               niter::Int=10000,
                               burnin::Int=1000,
                               thin::Int=1,
                               rng::AbstractRNG=Random.GLOBAL_RNG) -> MCMCChain

Perform Bayesian linear regression using Gibbs sampling.

Model: y = Xβ + ε, ε ~ N(0, σ²I)
Priors: β ~ N(μ₀, Σ₀), σ² ~ Scaled-Inv-χ²(ν, s²)

# Arguments
- `y`: Response vector (n × 1)
- `X`: Design matrix (n × p)
- `prior_β`: Prior for regression coefficients (default: diffuse normal)
- `prior_σ²`: Prior for residual variance (default: weakly informative)
- `niter`: Number of MCMC iterations
- `burnin`: Burn-in period
- `thin`: Thinning interval
- `rng`: Random number generator

# Returns
MCMCChain containing posterior samples

# Algorithm
Gibbs sampler alternating between:
1. β | σ², y ~ N(μ_n, Σ_n) [multivariate normal]
2. σ² | β, y ~ Scaled-Inv-χ²(ν_n, s²_n)

# Example
```julia
X = [ones(100) randn(100, 4)]  # Intercept + 4 predictors
β_true = [1.0, 2.0, -1.0, 0.5, 0.0]
y = X * β_true + 0.5 * randn(100)

chain = bayesian_linear_regression(y, X, niter=10000)
posterior_summary(chain)
```

# Reference
Sorensen & Gianola (2002), Chapter 4
"""
function bayesian_linear_regression(
    y::AbstractVector{T},
    X::AbstractMatrix{T};
    prior_β::Union{NormalPrior, Nothing}=nothing,
    prior_σ²::Union{ScaledInverseChiSquaredPrior, Nothing}=nothing,
    niter::Int=DEFAULT_MCMC_ITER,
    burnin::Int=DEFAULT_BURNIN,
    thin::Int=DEFAULT_THIN,
    rng::AbstractRNG=Random.GLOBAL_RNG
) where T<:Real

    # Validate inputs
    n, p = validate_dimensions(y, X)
    n_stored = validate_mcmc_params(niter, burnin, thin)

    # Set default priors
    if isnothing(prior_β)
        # Diffuse prior: N(0, 1000I)
        prior_β = NormalPrior(0.0, DEFAULT_PRIOR_VAR)
    end

    if isnothing(prior_σ²)
        # Weakly informative prior based on variance of y
        prior_σ² = weakly_informative_variance_prior(var(y))
    end

    # Pre-compute fixed quantities
    XtX = X' * X
    Xty = X' * y

    # Prior precision matrix for β (assuming independent priors)
    prior_prec_β = (1.0 / prior_β.σ²) * I(p)
    prior_mean_β = fill(prior_β.μ, p)

    # Storage for samples
    β_samples = Matrix{T}(undef, n_stored, p)
    σ²_samples = Vector{T}(undef, n_stored)
    loglik_samples = Vector{T}(undef, n_stored)

    # Initialize parameters
    β_current = zeros(T, p)
    σ²_current = var(y)

    # Parameter names
    param_names = vcat([Symbol("β_$i") for i in 1:p], [:σ²])

    # Gibbs sampling
    sample_idx = 0

    for iter in 1:niter
        # Sample β | σ², y
        # Posterior: N(μ_n, Σ_n)
        # Σ_n = (X'X/σ² + prior_prec)⁻¹
        # μ_n = Σ_n * (X'y/σ² + prior_prec * prior_mean)

        post_prec = XtX / σ²_current + prior_prec_β
        post_var = inv(Symmetric(post_prec))
        post_mean = post_var * (Xty / σ²_current + prior_prec_β * prior_mean_β)

        # Sample from multivariate normal
        chol = cholesky(Symmetric(post_var))
        β_current = post_mean + chol.L * randn(rng, p)

        # Sample σ² | β, y
        # Posterior: Scaled-Inv-χ²(ν_n, s²_n)
        residuals = y - X * β_current
        ss = sum(residuals.^2)

        ν_n = prior_σ².ν + n
        s²_n = (prior_σ².ν * prior_σ².s² + ss) / ν_n

        σ²_current = rscaled_inv_chisq(1, ν_n, s²_n, rng=rng)[1]

        # Store samples after burn-in
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            β_samples[sample_idx, :] = β_current
            σ²_samples[sample_idx] = σ²_current

            # Log-likelihood
            loglik_samples[sample_idx] = sum(dnorm.(residuals, μ=0.0,
                                                     σ=sqrt(σ²_current), log=true))
        end
    end

    # Combine samples
    all_samples = hcat(β_samples, σ²_samples)

    return MCMCChain(
        all_samples,
        param_names,
        niter,
        burnin,
        thin,
        1.0,  # Gibbs has acceptance rate 1
        loglik_samples
    )
end

# =============================================================================
# Conjugate Bayesian Inference
# =============================================================================

"""
    conjugate_normal_mean(y::AbstractVector, known_σ²::Real,
                          prior::NormalPrior) -> NormalPrior

Compute the posterior for a normal mean with known variance (conjugate analysis).

Model: yᵢ ~ N(μ, σ²), i = 1,...,n
Prior: μ ~ N(μ₀, σ²₀)
Posterior: μ | y ~ N(μ_n, σ²_n)

# Arguments
- `y`: Observations
- `known_σ²`: Known variance σ²
- `prior`: Normal prior on μ

# Returns
NormalPrior representing the posterior distribution

# Formulas
- σ²_n = (1/σ²₀ + n/σ²)⁻¹
- μ_n = σ²_n * (μ₀/σ²₀ + n*ȳ/σ²)

# Example
```julia
y = randn(100)  # True μ = 0
prior = NormalPrior(0.0, 100.0)  # Diffuse prior
posterior = conjugate_normal_mean(y, 1.0, prior)
println("Posterior mean: $(posterior.μ)")
```
"""
function conjugate_normal_mean(y::AbstractVector{T}, known_σ²::Real,
                                prior::NormalPrior) where T<:Real
    validate_positive(known_σ², name="known_σ²")

    n = length(y)
    ȳ = mean(y)

    # Prior and data precisions
    τ₀ = 1 / prior.σ²
    τ_data = n / known_σ²

    # Posterior precision and variance
    τ_n = τ₀ + τ_data
    σ²_n = 1 / τ_n

    # Posterior mean
    μ_n = σ²_n * (τ₀ * prior.μ + τ_data * ȳ)

    return NormalPrior(μ_n, σ²_n)
end

"""
    conjugate_normal_variance(y::AbstractVector, known_μ::Real,
                              prior::ScaledInverseChiSquaredPrior) -> ScaledInverseChiSquaredPrior

Compute the posterior for normal variance with known mean.

Model: yᵢ ~ N(μ, σ²), i = 1,...,n
Prior: σ² ~ Scaled-Inv-χ²(ν₀, s²₀)
Posterior: σ² | y ~ Scaled-Inv-χ²(ν_n, s²_n)

# Arguments
- `y`: Observations
- `known_μ`: Known mean μ
- `prior`: Scaled inverse chi-squared prior on σ²

# Returns
ScaledInverseChiSquaredPrior representing the posterior

# Formulas
- ν_n = ν₀ + n
- ν_n * s²_n = ν₀ * s²₀ + Σ(yᵢ - μ)²
"""
function conjugate_normal_variance(y::AbstractVector{T}, known_μ::Real,
                                   prior::ScaledInverseChiSquaredPrior) where T<:Real
    n = length(y)
    ss = sum((y .- known_μ).^2)

    ν_n = prior.ν + n
    s²_n = (prior.ν * prior.s² + ss) / ν_n

    return ScaledInverseChiSquaredPrior(ν_n, s²_n)
end

"""
    conjugate_binomial(successes::Int, trials::Int, prior::BetaPrior) -> BetaPrior

Compute the posterior for a binomial proportion (conjugate analysis).

Model: k ~ Binomial(n, π)
Prior: π ~ Beta(α₀, β₀)
Posterior: π | k ~ Beta(α₀ + k, β₀ + n - k)

# Arguments
- `successes`: Number of successes k
- `trials`: Number of trials n
- `prior`: Beta prior on π

# Returns
BetaPrior representing the posterior
"""
function conjugate_binomial(successes::Int, trials::Int, prior::BetaPrior)
    successes >= 0 || throw(DomainError(successes, "successes must be non-negative"))
    successes <= trials || throw(ArgumentError("successes cannot exceed trials"))

    return BetaPrior(prior.α + successes, prior.β + trials - successes)
end

# =============================================================================
# Maximum A Posteriori (MAP) Estimation
# =============================================================================

"""
    map_linear_regression(y::AbstractVector, X::AbstractMatrix;
                          prior_β::Union{NormalPrior, Nothing}=nothing,
                          prior_σ²::Union{ScaledInverseChiSquaredPrior, Nothing}=nothing) -> NamedTuple

Compute MAP estimates for Bayesian linear regression.

Finds (β̂, σ̂²) that maximize the posterior density:
    (β̂, σ̂²) = argmax p(β, σ² | y)

# Arguments
- `y`: Response vector
- `X`: Design matrix
- `prior_β`: Normal prior for β (default: diffuse)
- `prior_σ²`: Prior for σ² (default: weakly informative)

# Returns
Named tuple with:
- `β`: MAP estimate of coefficients
- `σ²`: MAP estimate of residual variance
- `logposterior`: Log posterior density at MAP

# Note
For ridge regression priors, this is equivalent to penalized least squares.
"""
function map_linear_regression(
    y::AbstractVector{T},
    X::AbstractMatrix{T};
    prior_β::Union{NormalPrior, Nothing}=nothing,
    prior_σ²::Union{ScaledInverseChiSquaredPrior, Nothing}=nothing
) where T<:Real

    n, p = validate_dimensions(y, X)

    # Default priors
    if isnothing(prior_β)
        prior_β = NormalPrior(0.0, DEFAULT_PRIOR_VAR)
    end
    if isnothing(prior_σ²)
        prior_σ² = weakly_informative_variance_prior(var(y))
    end

    # Ridge-like penalty from prior
    λ = 1.0 / prior_β.σ²

    # MAP estimate for β (penalized least squares)
    XtX = X' * X
    Xty = X' * y
    β_map = (XtX + λ * I(p)) \ (Xty + λ * prior_β.μ * ones(p))

    # Residuals
    residuals = y - X * β_map
    ss = sum(residuals.^2)

    # MAP estimate for σ² (mode of posterior scaled inverse chi-squared)
    ν_n = prior_σ².ν + n
    # Mode of Scaled-Inv-χ²(ν, s²) is νs²/(ν+2)
    σ²_map = (prior_σ².ν * prior_σ².s² + ss) / (ν_n + 2)

    # Log posterior at MAP
    log_lik = sum(dnorm.(residuals, μ=0.0, σ=sqrt(σ²_map), log=true))
    log_prior_β = sum(dnorm.(β_map, μ=prior_β.μ, σ=sqrt(prior_β.σ²), log=true))
    log_prior_σ² = dscaled_inv_chisq(σ²_map, prior_σ².ν, prior_σ².s², log=true)

    log_posterior = log_lik + log_prior_β + log_prior_σ²

    return (β=β_map, σ²=σ²_map, logposterior=log_posterior)
end

# =============================================================================
# Empirical Bayes
# =============================================================================

"""
    empirical_bayes_normal(y::AbstractVector, X::AbstractMatrix) -> NamedTuple

Estimate prior hyperparameters from the data (Empirical Bayes).

For linear regression, estimates the prior variance for β from the marginal
likelihood by treating y | σ²_β, σ²_e ~ N(0, σ²_β XX' + σ²_e I).

# Arguments
- `y`: Response vector
- `X`: Design matrix

# Returns
Named tuple with estimated hyperparameters:
- `σ²_β`: Estimated prior variance for β
- `σ²_e`: Estimated residual variance

# Method
Uses REML-like estimation treating the prior variance as a variance component.

# Reference
Morris (1983), Parametric Empirical Bayes Inference
"""
function empirical_bayes_normal(y::AbstractVector{T}, X::AbstractMatrix{T}) where T<:Real
    n, p = size(X)

    # Initial estimates using OLS
    β_ols = X \ y
    residuals = y - X * β_ols
    σ²_e_init = sum(residuals.^2) / (n - p)

    # Estimate prior variance using method of moments
    # Var(β̂_OLS) = σ²_e (X'X)⁻¹
    # If β ~ N(0, σ²_β I), then Var(β) = σ²_β
    # Match: E[β̂'β̂] = tr(Var(β̂)) + E[β]'E[β] = p * σ²_e / λ_avg + p * σ²_β

    XtX = X' * X
    λ = eigvals(Symmetric(XtX))
    λ_avg = mean(λ)

    β_norm_sq = sum(β_ols.^2)

    # Method of moments estimate
    σ²_β = max(0, (β_norm_sq / p) - (σ²_e_init / λ_avg))

    return (σ²_β=σ²_β, σ²_e=σ²_e_init)
end

# =============================================================================
# Posterior Predictive Inference
# =============================================================================

"""
    posterior_predictive(X_new::AbstractMatrix, chain::MCMCChain;
                         include_residual::Bool=true) -> Matrix

Generate samples from the posterior predictive distribution.

For new observations x*, the posterior predictive is:
    p(y* | y) = ∫ p(y* | β, σ²) p(β, σ² | y) dβ dσ²

# Arguments
- `X_new`: Design matrix for new observations (n_new × p)
- `chain`: MCMC chain from bayesian_linear_regression
- `include_residual`: If true, add residual noise (default: true)

# Returns
n_samples × n_new matrix of predictive samples

# Example
```julia
# Train model
chain = bayesian_linear_regression(y_train, X_train, niter=10000)

# Predict for new data
X_test = [ones(20) randn(20, 4)]
y_pred_samples = posterior_predictive(X_test, chain)

# Point prediction and interval
y_pred = vec(mean(y_pred_samples, dims=1))
lower, upper = posterior_predictive_interval(y_pred_samples, 0.95)
```
"""
function posterior_predictive(X_new::AbstractMatrix{T}, chain::MCMCChain;
                               include_residual::Bool=true) where T<:Real
    n_new = size(X_new, 1)
    n_samples = size(chain.samples, 1)

    # Find β and σ² columns in chain
    β_cols = findall(n -> startswith(String(n), "β_"), chain.parameter_names)
    σ²_col = findfirst(==(:σ²), chain.parameter_names)

    p = length(β_cols)
    size(X_new, 2) == p || throw(DimensionMismatch(
        "X_new must have $p columns to match the model"
    ))

    # Storage
    y_pred = Matrix{T}(undef, n_samples, n_new)

    for s in 1:n_samples
        β_s = chain.samples[s, β_cols]
        σ²_s = chain.samples[s, σ²_col]

        μ_pred = X_new * β_s

        if include_residual
            y_pred[s, :] = μ_pred + sqrt(σ²_s) * randn(n_new)
        else
            y_pred[s, :] = μ_pred
        end
    end

    return y_pred
end

# =============================================================================
# Bayesian Model Averaging
# =============================================================================

"""
    bayesian_model_average(models::Vector{<:MCMCChain},
                           model_probs::AbstractVector) -> MCMCChain

Perform Bayesian Model Averaging across multiple models.

Given models M₁, M₂, ..., Mₖ with posterior model probabilities
P(Mₖ|y), the BMA posterior for parameter θ is:
    p(θ|y) = ∑ₖ P(Mₖ|y) p(θ|y, Mₖ)

# Arguments
- `models`: Vector of MCMC chains from different models
- `model_probs`: Posterior model probabilities (must sum to 1)

# Returns
MCMCChain with BMA samples

# Note
Parameters must have the same names across models.
Missing parameters in a model are treated as 0.
"""
function bayesian_model_average(models::Vector{<:MCMCChain},
                                model_probs::AbstractVector{T}) where T<:Real
    n_models = length(models)
    length(model_probs) == n_models || throw(DimensionMismatch(
        "model_probs length must match number of models"
    ))
    abs(sum(model_probs) - 1.0) < 1e-8 || throw(ArgumentError(
        "model_probs must sum to 1"
    ))

    # Find all unique parameter names
    all_params = unique(vcat([m.parameter_names for m in models]...))
    n_params = length(all_params)

    # Get total samples
    n_samples = sum(size(m.samples, 1) for m in models)

    # Allocate based on model probabilities
    samples_per_model = round.(Int, model_probs .* n_samples)
    samples_per_model[1] += n_samples - sum(samples_per_model)  # Adjust for rounding

    # Build BMA samples
    bma_samples = Matrix{Float64}(undef, n_samples, n_params)
    bma_loglik = Vector{Float64}(undef, n_samples)

    current_row = 1
    for (k, model) in enumerate(models)
        n_take = samples_per_model[k]
        if n_take == 0
            continue
        end

        # Randomly select samples from this model
        model_n = size(model.samples, 1)
        selected_idx = sample(1:model_n, n_take, replace=n_take > model_n)

        for (local_idx, s) in enumerate(selected_idx)
            row = current_row + local_idx - 1

            for (j, param) in enumerate(all_params)
                col = findfirst(==(param), model.parameter_names)
                if isnothing(col)
                    bma_samples[row, j] = 0.0
                else
                    bma_samples[row, j] = model.samples[s, col]
                end
            end

            bma_loglik[row] = model.loglik[s]
        end

        current_row += n_take
    end

    return MCMCChain(
        bma_samples,
        all_params,
        n_samples,
        0,
        1,
        1.0,
        bma_loglik
    )
end
