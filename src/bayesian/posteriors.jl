# =============================================================================
# posteriors.jl - Posterior distribution computation and analysis
# =============================================================================
#
# This module provides tools for computing and analyzing posterior distributions
# in Bayesian inference. Central to Bayesian analysis, the posterior combines
# prior beliefs with observed data through Bayes' theorem:
#
#     p(θ|y) = p(y|θ)p(θ) / p(y)
#
# Author: StatisticalLearningGenetics Development Team
# Reference: Sorensen & Gianola (2019), Chapter 3
# =============================================================================

using Statistics
using LinearAlgebra
using StatsBase

# =============================================================================
# Posterior Summary Functions
# =============================================================================

"""
    posterior_mean(samples::AbstractVector) -> Real

Compute the posterior mean from MCMC samples.

The posterior mean is the Bayes estimator under squared error loss.

# Arguments
- `samples`: Vector of MCMC samples from the posterior

# Returns
Sample mean of the posterior

# Example
```julia
# After MCMC sampling
mean_β = posterior_mean(chain.samples[:, 1])
```

# Reference
Sorensen & Gianola (2002), Section 4.2
"""
function posterior_mean(samples::AbstractVector{T}) where T<:Real
    return mean(samples)
end

"""
    posterior_mean(chain::MCMCChain, param::Symbol) -> Real

Extract posterior mean for a named parameter from an MCMC chain.
"""
function posterior_mean(chain::MCMCChain, param::Symbol)
    return posterior_mean(chain[:, param])
end

"""
    posterior_mean(samples::AbstractMatrix) -> Vector

Compute posterior means for all parameters (matrix columns).
"""
function posterior_mean(samples::AbstractMatrix{T}) where T<:Real
    return vec(mean(samples, dims=1))
end

# =============================================================================

"""
    posterior_median(samples::AbstractVector) -> Real

Compute the posterior median from MCMC samples.

The median is the Bayes estimator under absolute error loss.

# Arguments
- `samples`: Vector of MCMC samples

# Returns
Sample median of the posterior
"""
function posterior_median(samples::AbstractVector{T}) where T<:Real
    return median(samples)
end

"""
    posterior_median(chain::MCMCChain, param::Symbol) -> Real

Extract posterior median for a named parameter.
"""
function posterior_median(chain::MCMCChain, param::Symbol)
    return posterior_median(chain[:, param])
end

# =============================================================================

"""
    posterior_mode(samples::AbstractVector; bandwidth::Union{Nothing,Real}=nothing) -> Real

Estimate the posterior mode from MCMC samples using kernel density estimation.

The mode is the Bayes estimator under 0-1 loss.

# Arguments
- `samples`: Vector of MCMC samples
- `bandwidth`: KDE bandwidth (default: Silverman's rule)

# Returns
Estimated mode (value with highest density)

# Method
Uses kernel density estimation to find the maximum of the posterior density.
"""
function posterior_mode(samples::AbstractVector{T};
                        bandwidth::Union{Nothing,Real}=nothing) where T<:Real
    n = length(samples)
    n >= 10 || @warn "Few samples for mode estimation; consider more iterations"

    # Silverman's rule of thumb for bandwidth
    if isnothing(bandwidth)
        σ = std(samples)
        iqr_samples = iqr(samples)
        bandwidth = 0.9 * min(σ, iqr_samples/1.34) * n^(-0.2)
    end

    # Evaluate density on a grid
    x_min, x_max = extrema(samples)
    margin = 3 * bandwidth
    grid = range(x_min - margin, x_max + margin, length=1000)

    # Kernel density estimation (Gaussian kernel)
    densities = zeros(length(grid))
    for (i, x) in enumerate(grid)
        for s in samples
            densities[i] += exp(-0.5 * ((x - s) / bandwidth)^2)
        end
    end

    # Find maximum
    idx = argmax(densities)
    return grid[idx]
end

# =============================================================================

"""
    posterior_variance(samples::AbstractVector) -> Real

Compute the posterior variance from MCMC samples.

# Arguments
- `samples`: Vector of MCMC samples

# Returns
Sample variance of the posterior
"""
function posterior_variance(samples::AbstractVector{T}) where T<:Real
    return var(samples)
end

"""
    posterior_std(samples::AbstractVector) -> Real

Compute the posterior standard deviation from MCMC samples.
"""
function posterior_std(samples::AbstractVector{T}) where T<:Real
    return std(samples)
end

"""
    posterior_covariance(samples::AbstractMatrix) -> Matrix

Compute the posterior covariance matrix from multivariate MCMC samples.

# Arguments
- `samples`: n_samples × n_params matrix

# Returns
Covariance matrix of posterior distribution
"""
function posterior_covariance(samples::AbstractMatrix{T}) where T<:Real
    return cov(samples)
end

# =============================================================================

"""
    posterior_interval(samples::AbstractVector, prob::Real=0.95) -> Tuple{Real, Real}

Compute an equal-tailed posterior credible interval.

An equal-tailed interval places (1-prob)/2 probability in each tail.

# Arguments
- `samples`: Vector of MCMC samples
- `prob`: Probability mass to contain (default: 0.95)

# Returns
Tuple (lower, upper) containing the interval bounds

# Example
```julia
lower, upper = posterior_interval(samples, 0.95)
# 95% of posterior mass is between lower and upper
```

# Reference
Sorensen & Gianola (2019), Section 3.4
"""
function posterior_interval(samples::AbstractVector{T}, prob::Real=0.95) where T<:Real
    0 < prob < 1 || throw(DomainError(prob, "prob must be in (0, 1)"))

    α = 1 - prob
    lower_q = α / 2
    upper_q = 1 - α / 2

    lower = quantile(samples, lower_q)
    upper = quantile(samples, upper_q)

    return (lower, upper)
end

"""
    posterior_interval(chain::MCMCChain, param::Symbol, prob::Real=0.95)

Extract posterior interval for a named parameter.
"""
function posterior_interval(chain::MCMCChain, param::Symbol, prob::Real=0.95)
    return posterior_interval(chain[:, param], prob)
end

# =============================================================================

"""
    hpd_interval(samples::AbstractVector, prob::Real=0.95) -> Tuple{Real, Real}

Compute the Highest Posterior Density (HPD) interval.

The HPD interval is the narrowest interval containing the specified probability.
For symmetric, unimodal distributions, this equals the equal-tailed interval.
For skewed distributions, HPD intervals are shorter.

# Arguments
- `samples`: Vector of MCMC samples
- `prob`: Probability mass to contain (default: 0.95)

# Returns
Tuple (lower, upper) containing the HPD interval bounds

# Algorithm
1. Sort the samples
2. Consider all contiguous intervals containing prob*n samples
3. Return the shortest such interval

# Example
```julia
lower, upper = hpd_interval(samples, 0.95)
# This is the shortest interval containing 95% of posterior mass
```

# Reference
Chen & Shao (1999), Monte Carlo estimation of Bayesian credible intervals
"""
function hpd_interval(samples::AbstractVector{T}, prob::Real=0.95) where T<:Real
    0 < prob < 1 || throw(DomainError(prob, "prob must be in (0, 1)"))

    n = length(samples)
    n_in_interval = Int(ceil(prob * n))

    sorted_samples = sort(samples)

    # Find the shortest interval containing n_in_interval samples
    min_width = Inf
    best_lower = sorted_samples[1]
    best_upper = sorted_samples[end]

    for i in 1:(n - n_in_interval + 1)
        lower = sorted_samples[i]
        upper = sorted_samples[i + n_in_interval - 1]
        width = upper - lower

        if width < min_width
            min_width = width
            best_lower = lower
            best_upper = upper
        end
    end

    return (best_lower, best_upper)
end

"""
    hpd_interval(chain::MCMCChain, param::Symbol, prob::Real=0.95)

Extract HPD interval for a named parameter.
"""
function hpd_interval(chain::MCMCChain, param::Symbol, prob::Real=0.95)
    return hpd_interval(chain[:, param], prob)
end

# =============================================================================

"""
    posterior_probability(samples::AbstractVector, threshold::Real;
                          direction::Symbol=:greater) -> Real

Compute the posterior probability of exceeding (or being below) a threshold.

# Arguments
- `samples`: Vector of MCMC samples
- `threshold`: Threshold value
- `direction`: `:greater` for P(θ > threshold), `:less` for P(θ < threshold)

# Returns
Estimated posterior probability

# Example
```julia
# Probability that heritability exceeds 0.5
p = posterior_probability(h2_samples, 0.5, direction=:greater)
```
"""
function posterior_probability(samples::AbstractVector{T}, threshold::Real;
                               direction::Symbol=:greater) where T<:Real
    if direction == :greater
        return mean(samples .> threshold)
    elseif direction == :less
        return mean(samples .< threshold)
    else
        throw(ArgumentError("direction must be :greater or :less"))
    end
end

# =============================================================================
# Posterior Predictive Distribution
# =============================================================================

"""
    posterior_predictive_mean(y_pred_samples::AbstractMatrix) -> Vector

Compute posterior predictive means from predictive samples.

# Arguments
- `y_pred_samples`: n_samples × n_predictions matrix

# Returns
Vector of posterior predictive means for each prediction
"""
function posterior_predictive_mean(y_pred_samples::AbstractMatrix{T}) where T<:Real
    return vec(mean(y_pred_samples, dims=1))
end

"""
    posterior_predictive_interval(y_pred_samples::AbstractMatrix,
                                  prob::Real=0.95) -> Tuple{Vector, Vector}

Compute posterior predictive intervals.

# Arguments
- `y_pred_samples`: n_samples × n_predictions matrix
- `prob`: Probability mass (default: 0.95)

# Returns
Tuple (lower, upper) of vectors containing interval bounds
"""
function posterior_predictive_interval(y_pred_samples::AbstractMatrix{T},
                                       prob::Real=0.95) where T<:Real
    n_pred = size(y_pred_samples, 2)
    lower = Vector{T}(undef, n_pred)
    upper = Vector{T}(undef, n_pred)

    for j in 1:n_pred
        lower[j], upper[j] = posterior_interval(y_pred_samples[:, j], prob)
    end

    return (lower, upper)
end

# =============================================================================
# Model Comparison
# =============================================================================

"""
    marginal_likelihood(loglik_samples::AbstractVector; method::Symbol=:harmonic) -> Real

Estimate the marginal likelihood (evidence) from MCMC samples.

The marginal likelihood is:
    p(y) = ∫ p(y|θ) p(θ) dθ

Used for Bayesian model comparison via Bayes factors.

# Arguments
- `loglik_samples`: Vector of log-likelihood values at each MCMC iteration
- `method`: Estimation method
  - `:harmonic`: Harmonic mean estimator (simple but high variance)
  - `:arithmetic`: Arithmetic mean of importance weights (if prior samples available)

# Returns
Estimated log marginal likelihood

# Warning
The harmonic mean estimator can have high variance and may give unreliable
results. Consider using more sophisticated methods like bridge sampling.

# Reference
Newton & Raftery (1994); Sorensen & Gianola (2002), Chapter 12
"""
function marginal_likelihood(loglik_samples::AbstractVector{T};
                             method::Symbol=:harmonic) where T<:Real
    if method == :harmonic
        # Harmonic mean estimator: 1/p(y) ≈ mean(1/p(y|θ))
        # So p(y) ≈ 1/mean(exp(-loglik))
        # For numerical stability, work in log space
        max_loglik = maximum(loglik_samples)
        shifted = loglik_samples .- max_loglik
        log_mean_inv = log(mean(exp.(-shifted)))
        return max_loglik - log_mean_inv
    else
        throw(ArgumentError("Unknown method: $method"))
    end
end

"""
    bayes_factor(model1_loglik::AbstractVector, model2_loglik::AbstractVector) -> Real

Compute the Bayes factor comparing two models.

    BF₁₂ = p(y|M₁) / p(y|M₂)

# Arguments
- `model1_loglik`: Log-likelihood samples from model 1
- `model2_loglik`: Log-likelihood samples from model 2

# Returns
Log Bayes factor: log(BF₁₂)

# Interpretation
- log(BF) > 0: Evidence favors model 1
- log(BF) < 0: Evidence favors model 2
- |log(BF)| > 2: Strong evidence
- |log(BF)| > 5: Very strong evidence

# Reference
Kass & Raftery (1995), Bayes Factors
"""
function bayes_factor(model1_loglik::AbstractVector{T},
                      model2_loglik::AbstractVector{T}) where T<:Real
    log_ml1 = marginal_likelihood(model1_loglik)
    log_ml2 = marginal_likelihood(model2_loglik)
    return log_ml1 - log_ml2
end

"""
    dic(loglik_samples::AbstractVector, loglik_at_mean::Real) -> Real

Compute the Deviance Information Criterion (DIC).

    DIC = D̄ + pD

where D̄ is the posterior mean deviance and pD is the effective number of
parameters (complexity penalty).

# Arguments
- `loglik_samples`: Log-likelihood at each MCMC sample
- `loglik_at_mean`: Log-likelihood evaluated at posterior mean of parameters

# Returns
DIC value (lower is better)

# Computation
- D̄ = mean(-2 * loglik_samples) = -2 * mean(loglik_samples)
- pD = D̄ - D(θ̄) = D̄ - (-2 * loglik_at_mean)
- DIC = D̄ + pD = 2*D̄ - D(θ̄)

# Reference
Spiegelhalter et al. (2002); Sorensen & Gianola (2019)
"""
function dic(loglik_samples::AbstractVector{T}, loglik_at_mean::Real) where T<:Real
    # Posterior mean deviance
    D_bar = -2 * mean(loglik_samples)

    # Deviance at posterior mean
    D_theta_bar = -2 * loglik_at_mean

    # Effective number of parameters
    pD = D_bar - D_theta_bar

    # DIC
    return D_bar + pD
end

"""
    waic(loglik_matrix::AbstractMatrix) -> NamedTuple

Compute the Widely Applicable Information Criterion (WAIC).

WAIC provides an asymptotically unbiased estimate of out-of-sample predictive
accuracy for Bayesian models.

# Arguments
- `loglik_matrix`: n_samples × n_observations matrix of log-likelihoods
  Each row is a posterior sample, each column is an observation

# Returns
Named tuple with:
- `waic`: WAIC value
- `lppd`: Log pointwise predictive density
- `p_waic`: Effective number of parameters
- `se`: Standard error of WAIC

# Reference
Watanabe (2010); Vehtari et al. (2017)
"""
function waic(loglik_matrix::AbstractMatrix{T}) where T<:Real
    n_samples, n_obs = size(loglik_matrix)

    # Log pointwise predictive density
    # lppd = ∑ᵢ log(1/S ∑ₛ p(yᵢ|θˢ))
    lppd = 0.0
    p_waic = 0.0
    pointwise_lppd = zeros(T, n_obs)

    for i in 1:n_obs
        loglik_i = loglik_matrix[:, i]

        # Log of mean likelihood (using log-sum-exp trick)
        max_ll = maximum(loglik_i)
        lppd_i = max_ll + log(mean(exp.(loglik_i .- max_ll)))
        pointwise_lppd[i] = lppd_i
        lppd += lppd_i

        # Variance of log-likelihood (for pWAIC2)
        p_waic += var(loglik_i)
    end

    waic_val = -2 * (lppd - p_waic)

    # Standard error using pointwise values
    pointwise_waic = -2 * (pointwise_lppd .- var.(eachcol(loglik_matrix)))
    se = sqrt(n_obs * var(pointwise_waic))

    return (waic=waic_val, lppd=lppd, p_waic=p_waic, se=se)
end

# =============================================================================
# Posterior Summary Table
# =============================================================================

"""
    posterior_summary(chain::MCMCChain; prob::Real=0.95) -> DataFrame

Create a summary table of posterior estimates.

# Arguments
- `chain`: MCMC chain with samples
- `prob`: Probability for credible intervals (default: 0.95)

# Returns
Table with columns: parameter, mean, median, std, lower, upper, ess, rhat

# Example
```julia
summary = posterior_summary(chain)
println(summary)
```
"""
function posterior_summary(chain::MCMCChain; prob::Real=0.95)
    n_params = length(chain.parameter_names)

    means = Vector{Float64}(undef, n_params)
    medians = Vector{Float64}(undef, n_params)
    stds = Vector{Float64}(undef, n_params)
    lowers = Vector{Float64}(undef, n_params)
    uppers = Vector{Float64}(undef, n_params)

    for (j, param) in enumerate(chain.parameter_names)
        samples = chain[:, param]
        means[j] = posterior_mean(samples)
        medians[j] = posterior_median(samples)
        stds[j] = posterior_std(samples)
        lowers[j], uppers[j] = hpd_interval(samples, prob)
    end

    return (
        parameter = chain.parameter_names,
        mean = means,
        median = medians,
        std = stds,
        lower = lowers,
        upper = uppers
    )
end

# =============================================================================
# Full Conditional Posteriors (Closed Form)
# =============================================================================

"""
    normal_posterior(prior::NormalPrior, data_mean::Real, data_var::Real,
                     n::Int) -> NormalPrior

Compute posterior for normal mean with known variance.

Prior: μ ~ N(μ₀, σ²₀)
Data: ȳ ~ N(μ, σ²/n)
Posterior: μ | y ~ N(μ_n, σ²_n)

# Arguments
- `prior`: Normal prior on μ
- `data_mean`: Sample mean ȳ
- `data_var`: Known data variance σ²
- `n`: Sample size

# Returns
NormalPrior representing the posterior distribution
"""
function normal_posterior(prior::NormalPrior, data_mean::Real,
                          data_var::Real, n::Int)
    # Prior precision and data precision
    τ₀ = 1 / prior.σ²
    τ_data = n / data_var

    # Posterior precision
    τ_n = τ₀ + τ_data

    # Posterior mean
    μ_n = (τ₀ * prior.μ + τ_data * data_mean) / τ_n

    # Posterior variance
    σ²_n = 1 / τ_n

    return NormalPrior(μ_n, σ²_n)
end

"""
    scaled_inv_chisq_posterior(prior::ScaledInverseChiSquaredPrior,
                               ss::Real, n::Int) -> ScaledInverseChiSquaredPrior

Compute posterior for variance with normal likelihood.

Prior: σ² ~ Scaled-Inv-χ²(ν₀, s²₀)
Data: Sum of squares SS with n observations
Posterior: σ² | y ~ Scaled-Inv-χ²(ν_n, s²_n)

# Arguments
- `prior`: Scaled inverse chi-squared prior
- `ss`: Sum of squared residuals
- `n`: Sample size

# Returns
ScaledInverseChiSquaredPrior representing the posterior
"""
function scaled_inv_chisq_posterior(prior::ScaledInverseChiSquaredPrior,
                                    ss::Real, n::Int)
    ν_n = prior.ν + n
    s²_n = (prior.ν * prior.s² + ss) / ν_n

    return ScaledInverseChiSquaredPrior(ν_n, s²_n)
end

"""
    beta_posterior(prior::BetaPrior, successes::Int, failures::Int) -> BetaPrior

Compute posterior for probability with binomial likelihood.

Prior: π ~ Beta(α₀, β₀)
Data: k successes in n trials
Posterior: π | data ~ Beta(α₀ + k, β₀ + n - k)

# Arguments
- `prior`: Beta prior
- `successes`: Number of successes
- `failures`: Number of failures

# Returns
BetaPrior representing the posterior
"""
function beta_posterior(prior::BetaPrior, successes::Int, failures::Int)
    α_n = prior.α + successes
    β_n = prior.β + failures
    return BetaPrior(α_n, β_n)
end
