# =============================================================================
# diagnostics.jl - MCMC Convergence Diagnostics
# =============================================================================
#
# Proper convergence assessment is essential for valid Bayesian inference.
# This module provides standard MCMC diagnostics.
#
# Author: StatisticalLearningGenetics Development Team
# Reference: Gelman et al. (2013); Sorensen & Gianola (2002)
# =============================================================================

using Statistics
using LinearAlgebra

# =============================================================================
# Effective Sample Size
# =============================================================================

"""
    effective_sample_size(samples::AbstractVector) -> Real

Compute the effective sample size (ESS) accounting for autocorrelation.

ESS represents the equivalent number of independent samples contained
in the correlated MCMC chain.

    ESS = n / (1 + 2∑ρₖ)

where ρₖ is the autocorrelation at lag k.

# Arguments
- `samples`: Vector of MCMC samples

# Returns
Effective sample size

# Interpretation
- ESS < 100: May need more samples
- ESS > 1000: Generally sufficient for most purposes

# Reference
Kass et al. (1998)
"""
function effective_sample_size(samples::AbstractVector{T}) where T<:Real
    n = length(samples)
    n > 1 || return 1.0

    # Compute autocorrelations
    max_lag = min(n - 1, 1000)
    acf = autocorrelation(samples, max_lag)

    # Sum until first negative pair (Geyer's initial monotone estimator)
    sum_acf = 0.0
    for k in 1:2:max_lag-1
        pair_sum = acf[k] + acf[k+1]
        if pair_sum < 0
            break
        end
        sum_acf += pair_sum
    end

    ess = n / (1 + 2 * sum_acf)
    return max(1.0, min(n, ess))
end

"""
    effective_sample_size(chain::MCMCChain) -> Vector

Compute ESS for all parameters in chain.
"""
function effective_sample_size(chain::MCMCChain)
    n_params = size(chain.samples, 2)
    ess = Vector{Float64}(undef, n_params)

    for j in 1:n_params
        ess[j] = effective_sample_size(chain.samples[:, j])
    end

    return ess
end

# =============================================================================
# Autocorrelation
# =============================================================================

"""
    autocorrelation(samples::AbstractVector, max_lag::Int) -> Vector

Compute sample autocorrelation function.

    ρₖ = Cov(xₜ, xₜ₊ₖ) / Var(xₜ)
"""
function autocorrelation(samples::AbstractVector{T}, max_lag::Int) where T<:Real
    n = length(samples)
    max_lag = min(max_lag, n - 1)

    μ = mean(samples)
    σ² = var(samples)

    if σ² ≈ 0
        return zeros(max_lag)
    end

    acf = Vector{T}(undef, max_lag)

    for k in 1:max_lag
        cov_k = 0.0
        for t in 1:(n - k)
            cov_k += (samples[t] - μ) * (samples[t + k] - μ)
        end
        acf[k] = cov_k / ((n - k) * σ²)
    end

    return acf
end

# =============================================================================
# Gelman-Rubin Diagnostic
# =============================================================================

"""
    gelman_rubin(chains::Vector{<:AbstractVector}) -> NamedTuple

Compute Gelman-Rubin R̂ statistic from multiple chains.

R̂ compares within-chain and between-chain variances.
At convergence, R̂ ≈ 1.

# Arguments
- `chains`: Vector of sample vectors (one per chain)

# Returns
Named tuple with:
- `R_hat`: Potential scale reduction factor
- `W`: Within-chain variance
- `B`: Between-chain variance

# Interpretation
- R̂ < 1.1: Convergence likely
- R̂ > 1.2: Chains have not converged

# Reference
Gelman & Rubin (1992)
"""
function gelman_rubin(chains::Vector{<:AbstractVector{T}}) where T<:Real
    m = length(chains)  # Number of chains
    m >= 2 || throw(ArgumentError("Need at least 2 chains"))

    n = minimum(length(c) for c in chains)
    all(length(c) >= n for c in chains) || @warn "Chains have different lengths"

    # Truncate to same length
    chains_equal = [c[1:n] for c in chains]

    # Chain means
    chain_means = [mean(c) for c in chains_equal]
    overall_mean = mean(chain_means)

    # Within-chain variance
    W = mean(var(c) for c in chains_equal)

    # Between-chain variance
    B = n * var(chain_means)

    # Variance estimate
    var_plus = ((n - 1) / n) * W + (1 / n) * B

    # Potential scale reduction factor
    R_hat = sqrt(var_plus / W)

    return (R_hat = R_hat, W = W, B = B)
end

"""
    gelman_rubin(chains::Vector{MCMCChain}) -> Matrix

Compute R̂ for all parameters across multiple chains.
"""
function gelman_rubin(chains::Vector{<:MCMCChain})
    n_chains = length(chains)
    n_params = size(chains[1].samples, 2)

    R_hat = Vector{Float64}(undef, n_params)

    for j in 1:n_params
        param_chains = [chain.samples[:, j] for chain in chains]
        result = gelman_rubin(param_chains)
        R_hat[j] = result.R_hat
    end

    return R_hat
end

# =============================================================================
# Geweke Diagnostic
# =============================================================================

"""
    geweke_test(samples::AbstractVector;
                first_frac::Real=0.1, last_frac::Real=0.5) -> NamedTuple

Perform Geweke's convergence diagnostic.

Compares means of first and last portions of a single chain.
Under convergence, the test statistic is standard normal.

# Arguments
- `samples`: MCMC samples
- `first_frac`: Fraction of samples from start (default: 0.1)
- `last_frac`: Fraction of samples from end (default: 0.5)

# Returns
Named tuple with:
- `z`: Test statistic (should be ~ N(0,1))
- `p_value`: Two-sided p-value

# Interpretation
- |z| > 2: Evidence of non-convergence
"""
function geweke_test(samples::AbstractVector{T};
                     first_frac::Real=0.1, last_frac::Real=0.5) where T<:Real
    n = length(samples)

    n_first = Int(floor(first_frac * n))
    n_last = Int(floor(last_frac * n))

    first_frac + last_frac < 1 || throw(ArgumentError(
        "first_frac + last_frac must be < 1"
    ))

    first_samples = samples[1:n_first]
    last_samples = samples[(n - n_last + 1):n]

    μ_first = mean(first_samples)
    μ_last = mean(last_samples)

    # Spectral density at zero (approximate with variance)
    var_first = var(first_samples) / n_first
    var_last = var(last_samples) / n_last

    z = (μ_first - μ_last) / sqrt(var_first + var_last)
    p_value = 2 * (1 - pnorm(abs(z)))

    return (z = z, p_value = p_value)
end

# =============================================================================
# Heidelberger-Welch Diagnostic
# =============================================================================

"""
    heidelberger_welch(samples::AbstractVector; α::Real=0.05) -> NamedTuple

Perform Heidelberger-Welch stationarity and half-width tests.

Tests whether the chain has reached stationarity and whether the
mean estimate has acceptable precision.

# Arguments
- `samples`: MCMC samples
- `α`: Significance level

# Returns
Named tuple with test results
"""
function heidelberger_welch(samples::AbstractVector{T}; α::Real=0.05) where T<:Real
    n = length(samples)

    # Stationarity test using Cramer-von Mises statistic
    # Simplified version: use spectral density ratio

    # Compute mean and SE
    μ = mean(samples)
    se = sqrt(var(samples) / effective_sample_size(samples))

    # Half-width
    z = qnorm(1 - α/2)
    half_width = z * se
    half_width_ratio = half_width / abs(μ)

    # Simple stationarity test: compare first and second halves
    n_half = n ÷ 2
    μ1 = mean(samples[1:n_half])
    μ2 = mean(samples[(n_half+1):end])
    se_diff = sqrt(var(samples) / n_half * 2)

    z_stat = abs(μ1 - μ2) / se_diff
    stationarity_passed = z_stat < qnorm(1 - α/2)

    # Half-width test: relative precision < 0.1 is typically acceptable
    halfwidth_passed = half_width_ratio < 0.1

    return (
        stationarity_passed = stationarity_passed,
        halfwidth_passed = halfwidth_passed,
        mean = μ,
        se = se,
        half_width = half_width,
        half_width_ratio = half_width_ratio
    )
end

# =============================================================================
# Chain Summary
# =============================================================================

"""
    chain_summary(chain::MCMCChain; prob::Real=0.95) -> NamedTuple

Generate comprehensive summary of MCMC chain.

# Returns
Named tuple with:
- `mean`: Posterior means
- `std`: Posterior standard deviations
- `median`: Posterior medians
- `lower`: Lower credible bounds
- `upper`: Upper credible bounds
- `ess`: Effective sample sizes
- `acceptance_rate`: Overall acceptance rate
"""
function chain_summary(chain::MCMCChain; prob::Real=0.95)
    n_params = length(chain.parameter_names)

    means = Vector{Float64}(undef, n_params)
    stds = Vector{Float64}(undef, n_params)
    medians = Vector{Float64}(undef, n_params)
    lowers = Vector{Float64}(undef, n_params)
    uppers = Vector{Float64}(undef, n_params)
    ess = Vector{Float64}(undef, n_params)

    for j in 1:n_params
        samples = chain.samples[:, j]
        means[j] = mean(samples)
        stds[j] = std(samples)
        medians[j] = median(samples)
        lowers[j], uppers[j] = hpd_interval(samples, prob)
        ess[j] = effective_sample_size(samples)
    end

    return (
        parameter = chain.parameter_names,
        mean = means,
        std = stds,
        median = medians,
        lower = lowers,
        upper = uppers,
        ess = ess,
        acceptance_rate = chain.acceptance_rate
    )
end

# =============================================================================
# Trace Diagnostics
# =============================================================================

"""
    check_convergence(chain::MCMCChain;
                      min_ess::Int=100,
                      max_rhat::Real=1.1) -> NamedTuple

Check overall convergence of MCMC chain.

# Returns
Named tuple with:
- `converged`: Overall convergence status
- `ess_ok`: ESS above minimum
- `problems`: List of convergence issues
"""
function check_convergence(chain::MCMCChain;
                           min_ess::Int=100,
                           max_rhat::Real=1.1)
    ess_vals = effective_sample_size(chain)

    problems = String[]

    # Check ESS
    ess_ok = all(ess_vals .>= min_ess)
    if !ess_ok
        low_ess_params = chain.parameter_names[ess_vals .< min_ess]
        push!(problems, "Low ESS for: $(join(low_ess_params, ", "))")
    end

    # Check acceptance rate (for MH)
    if chain.acceptance_rate < 0.1
        push!(problems, "Low acceptance rate: $(round(chain.acceptance_rate, digits=3))")
    elseif chain.acceptance_rate > 0.9 && chain.acceptance_rate < 1.0
        push!(problems, "High acceptance rate: $(round(chain.acceptance_rate, digits=3))")
    end

    converged = isempty(problems)

    return (
        converged = converged,
        ess_ok = ess_ok,
        min_ess = minimum(ess_vals),
        problems = problems
    )
end
