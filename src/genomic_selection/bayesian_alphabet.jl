# =============================================================================
# bayesian_alphabet.jl - Bayesian Regression Methods for Genomic Selection
# =============================================================================
#
# The "Bayesian Alphabet" refers to a family of Bayesian regression methods
# (BayesA, BayesB, BayesC, BayesCπ, BayesLasso, BayesR) for genomic prediction.
#
# These methods differ in their prior assumptions about marker effect
# distributions, allowing for different genetic architectures.
#
# Author: StatisticalLearningGenetics Development Team
# Reference: Meuwissen et al. (2001); Habier et al. (2011)
# =============================================================================

using LinearAlgebra
using Statistics
using Random
using ProgressMeter

# =============================================================================
# BayesA
# =============================================================================

"""
    fit(model::BayesA, y::AbstractVector, M::AbstractMatrix;
        X::Union{Nothing, AbstractMatrix}=nothing,
        niter::Int=50000, burnin::Int=10000, thin::Int=10,
        σ²_e_prior::Union{Nothing, ScaledInverseChiSquaredPrior}=nothing,
        rng::AbstractRNG=Random.GLOBAL_RNG) -> GenomicPredictionResult

Fit BayesA model for genomic prediction using Gibbs sampling.

# Model
    yᵢ = μ + ∑ⱼMᵢⱼαⱼ + εᵢ
    αⱼ | σ²ⱼ ~ N(0, σ²ⱼ)
    σ²ⱼ ~ Scaled-Inv-χ²(ν, S)
    ε ~ N(0, σ²_e I)

Each marker has its own variance σ²ⱼ, allowing marker-specific shrinkage.
Markers with large effects are shrunk less than markers with small effects.

# Arguments
- `model`: BayesA model with ν and S parameters
- `y`: Phenotypes (n × 1)
- `M`: Marker matrix (n × m)
- `X`: Fixed effects design
- `niter`: Total MCMC iterations
- `burnin`: Burn-in iterations
- `thin`: Thinning interval
- `σ²_e_prior`: Prior for residual variance
- `rng`: Random number generator

# Returns
GenomicPredictionResult with posterior mean marker effects and GEBVs

# Example
```julia
model = BayesA(ν=4.0, S=0.01)
result = fit(model, y, M, niter=50000)
gebv = result.gebv
```

# Reference
Meuwissen et al. (2001)
"""
function fit(model::BayesA, y::AbstractVector{T}, M::AbstractMatrix{T};
             X::Union{Nothing, AbstractMatrix}=nothing,
             niter::Int=50000, burnin::Int=10000, thin::Int=10,
             σ²_e_prior::Union{Nothing, ScaledInverseChiSquaredPrior}=nothing,
             rng::AbstractRNG=Random.GLOBAL_RNG,
             verbose::Bool=true) where T<:Real

    n, m = size(M)
    length(y) == n || throw(DimensionMismatch("y must have $n elements"))

    # Default X: intercept only
    if isnothing(X)
        X = ones(T, n, 1)
    end
    p = size(X, 2)

    # Default priors
    if isnothing(σ²_e_prior)
        σ²_e_prior = weakly_informative_variance_prior(var(y) * 0.5)
    end

    # Center M for numerical stability
    M_means = vec(mean(M, dims=1))
    M_centered = M .- M_means'

    # Precompute M'M diagonal
    M_sq = vec(sum(M_centered.^2, dims=1))

    # Number of stored samples
    n_stored = div(niter - burnin, thin)

    # Storage
    α_samples = zeros(T, n_stored, m)
    σ²_e_samples = zeros(T, n_stored)

    # Initialize
    β = zeros(T, p)
    α = zeros(T, m)
    σ²_α = fill(1.0, m)
    σ²_e = var(y) * 0.5

    # Working residuals
    ε = y - X * β - M_centered * α

    sample_idx = 0

    # Progress meter
    prog = verbose ? Progress(niter, desc="BayesA: ") : nothing

    for iter in 1:niter
        # Sample β (fixed effects)
        for j in 1:p
            ε .+= X[:, j] .* β[j]
            rhs = X[:, j]' * ε
            lhs = X[:, j]' * X[:, j]
            β[j] = rhs / lhs + sqrt(σ²_e / lhs) * randn(rng)
            ε .-= X[:, j] .* β[j]
        end

        # Sample α (marker effects)
        for j in 1:m
            if M_sq[j] == 0
                α[j] = 0.0
                continue
            end

            # Add back contribution
            ε .+= M_centered[:, j] .* α[j]

            # Posterior parameters
            lhs = M_sq[j] / σ²_e + 1 / σ²_α[j]
            rhs = M_centered[:, j]' * ε / σ²_e

            # Sample from conditional posterior
            post_mean = rhs / lhs
            post_var = 1 / lhs
            α[j] = post_mean + sqrt(post_var) * randn(rng)

            # Update residuals
            ε .-= M_centered[:, j] .* α[j]
        end

        # Sample σ²_α (marker-specific variances)
        for j in 1:m
            ν_n = model.ν + 1
            s²_n = (model.ν * model.S + α[j]^2) / ν_n
            σ²_α[j] = rscaled_inv_chisq(1, ν_n, s²_n, rng=rng)[1]
        end

        # Sample σ²_e
        ε_curr = y - X * β - M_centered * α
        ν_n = σ²_e_prior.ν + n
        s²_n = (σ²_e_prior.ν * σ²_e_prior.s² + sum(ε_curr.^2)) / ν_n
        σ²_e = rscaled_inv_chisq(1, ν_n, s²_n, rng=rng)[1]

        # Store samples
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            α_samples[sample_idx, :] = α
            σ²_e_samples[sample_idx] = σ²_e
        end

        verbose && next!(prog)
    end

    # Posterior means
    α_mean = vec(mean(α_samples, dims=1))
    σ²_e_mean = mean(σ²_e_samples)

    # GEBVs
    gebv = M_centered * α_mean

    # Genetic variance
    p_freq = vec(mean(M, dims=1)) / 2
    σ²_g = 2 * sum(p_freq .* (1 .- p_freq) .* α_mean.^2)

    h² = σ²_g / (σ²_g + σ²_e_mean)

    return GenomicPredictionResult(
        :bayesa,
        gebv,
        α_mean,
        β[1],
        σ²_g,
        σ²_e_mean,
        h²,
        converged=true
    )
end

# =============================================================================
# BayesB
# =============================================================================

"""
    fit(model::BayesB, y::AbstractVector, M::AbstractMatrix;
        X::Union{Nothing, AbstractMatrix}=nothing,
        niter::Int=50000, burnin::Int=10000, thin::Int=10,
        rng::AbstractRNG=Random.GLOBAL_RNG) -> GenomicPredictionResult

Fit BayesB model with variable selection.

# Model
    αⱼ | δⱼ, σ²ⱼ ~ N(0, δⱼσ²ⱼ)
    δⱼ ~ Bernoulli(1 - π)
    σ²ⱼ | δⱼ=1 ~ Scaled-Inv-χ²(ν, S)

Each marker is either included (δⱼ=1) with its own variance,
or excluded (δⱼ=0, αⱼ=0).

# Arguments
- `model`: BayesB model with π, ν, S parameters
- `y`, `M`, `X`: Data matrices
- `niter`, `burnin`, `thin`: MCMC parameters

# Returns
GenomicPredictionResult with posterior inclusion probabilities
"""
function fit(model::BayesB, y::AbstractVector{T}, M::AbstractMatrix{T};
             X::Union{Nothing, AbstractMatrix}=nothing,
             niter::Int=50000, burnin::Int=10000, thin::Int=10,
             rng::AbstractRNG=Random.GLOBAL_RNG,
             verbose::Bool=true) where T<:Real

    n, m = size(M)

    if isnothing(X)
        X = ones(T, n, 1)
    end
    p = size(X, 2)

    π = model.π
    ν = model.ν
    S = model.S

    # Center M
    M_centered = M .- mean(M, dims=1)
    M_sq = vec(sum(M_centered.^2, dims=1))

    n_stored = div(niter - burnin, thin)

    α_samples = zeros(T, n_stored, m)
    δ_samples = zeros(Int, n_stored, m)
    σ²_e_samples = zeros(T, n_stored)

    # Initialize
    β = zeros(T, p)
    α = zeros(T, m)
    δ = zeros(Int, m)  # Inclusion indicator
    σ²_α = fill(1.0, m)
    σ²_e = var(y) * 0.5

    ε = y - X * β

    sample_idx = 0
    prog = verbose ? Progress(niter, desc="BayesB: ") : nothing

    for iter in 1:niter
        # Sample β
        for j in 1:p
            ε .+= X[:, j] .* β[j]
            lhs = X[:, j]' * X[:, j] / σ²_e
            rhs = X[:, j]' * ε / σ²_e
            β[j] = rhs / lhs + sqrt(1 / lhs) * randn(rng)
            ε .-= X[:, j] .* β[j]
        end

        # Sample δ and α jointly
        for j in 1:m
            if M_sq[j] == 0
                α[j] = 0.0
                δ[j] = 0
                continue
            end

            ε .+= M_centered[:, j] .* α[j]

            # Log-likelihood ratio for inclusion
            Mj_ε = M_centered[:, j]' * ε

            # If included: posterior N(μ, σ²)
            lhs_inc = M_sq[j] / σ²_e + 1 / σ²_α[j]
            rhs_inc = Mj_ε / σ²_e
            post_mean = rhs_inc / lhs_inc
            post_var = 1 / lhs_inc

            # Log posterior odds
            log_bf = 0.5 * (log(σ²_α[j]) - log(post_var)) +
                     0.5 * post_mean^2 / post_var

            log_odds = log_bf + log(1 - π) - log(π)
            prob_inc = 1 / (1 + exp(-log_odds))

            if rand(rng) < prob_inc
                δ[j] = 1
                α[j] = post_mean + sqrt(post_var) * randn(rng)

                # Sample variance for this marker
                ν_n = ν + 1
                s²_n = (ν * S + α[j]^2) / ν_n
                σ²_α[j] = rscaled_inv_chisq(1, ν_n, s²_n, rng=rng)[1]
            else
                δ[j] = 0
                α[j] = 0.0
            end

            ε .-= M_centered[:, j] .* α[j]
        end

        # Sample σ²_e
        ε_curr = y - X * β - M_centered * α
        ν_n = 4.0 + n
        s²_n = (4.0 * var(y) * 0.5 + sum(ε_curr.^2)) / ν_n
        σ²_e = rscaled_inv_chisq(1, ν_n, s²_n, rng=rng)[1]

        # Store
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            α_samples[sample_idx, :] = α
            δ_samples[sample_idx, :] = δ
            σ²_e_samples[sample_idx] = σ²_e
        end

        verbose && next!(prog)
    end

    # Posterior means
    α_mean = vec(mean(α_samples, dims=1))
    pip = vec(mean(δ_samples, dims=1))  # Posterior inclusion probability
    σ²_e_mean = mean(σ²_e_samples)

    gebv = M_centered * α_mean

    p_freq = vec(mean(M, dims=1)) / 2
    σ²_g = 2 * sum(p_freq .* (1 .- p_freq) .* α_mean.^2)
    h² = σ²_g / (σ²_g + σ²_e_mean)

    return GenomicPredictionResult(
        :bayesb,
        gebv,
        α_mean,
        β[1],
        σ²_g,
        σ²_e_mean,
        h²,
        converged=true,
        pip=pip
    )
end

# =============================================================================
# BayesC
# =============================================================================

"""
    fit(model::BayesC, y::AbstractVector, M::AbstractMatrix;
        kwargs...) -> GenomicPredictionResult

Fit BayesC model - variable selection with common variance.

# Model
    αⱼ | δⱼ, σ²_α ~ N(0, δⱼσ²_α)
    δⱼ ~ Bernoulli(1 - π)
    σ²_α ~ Scaled-Inv-χ²(ν, S)

Unlike BayesB, all included markers share a common variance σ²_α.
"""
function fit(model::BayesC, y::AbstractVector{T}, M::AbstractMatrix{T};
             X::Union{Nothing, AbstractMatrix}=nothing,
             niter::Int=50000, burnin::Int=10000, thin::Int=10,
             rng::AbstractRNG=Random.GLOBAL_RNG,
             verbose::Bool=true) where T<:Real

    n, m = size(M)

    if isnothing(X)
        X = ones(T, n, 1)
    end
    p = size(X, 2)

    π = model.π

    M_centered = M .- mean(M, dims=1)
    M_sq = vec(sum(M_centered.^2, dims=1))

    n_stored = div(niter - burnin, thin)

    α_samples = zeros(T, n_stored, m)
    δ_samples = zeros(Int, n_stored, m)

    # Initialize
    β = zeros(T, p)
    α = zeros(T, m)
    δ = zeros(Int, m)
    σ²_α = 1.0  # Common variance for all markers
    σ²_e = var(y) * 0.5

    ε = y - X * β

    sample_idx = 0
    prog = verbose ? Progress(niter, desc="BayesC: ") : nothing

    for iter in 1:niter
        # Sample β
        for j in 1:p
            ε .+= X[:, j] .* β[j]
            lhs = X[:, j]' * X[:, j] / σ²_e
            rhs = X[:, j]' * ε / σ²_e
            β[j] = rhs / lhs + sqrt(1 / lhs) * randn(rng)
            ε .-= X[:, j] .* β[j]
        end

        # Sample δ and α
        for j in 1:m
            if M_sq[j] == 0
                α[j] = 0.0
                δ[j] = 0
                continue
            end

            ε .+= M_centered[:, j] .* α[j]

            Mj_ε = M_centered[:, j]' * ε

            lhs_inc = M_sq[j] / σ²_e + 1 / σ²_α
            rhs_inc = Mj_ε / σ²_e
            post_mean = rhs_inc / lhs_inc
            post_var = 1 / lhs_inc

            log_bf = 0.5 * (log(σ²_α) - log(post_var)) +
                     0.5 * post_mean^2 / post_var

            log_odds = log_bf + log(1 - π) - log(π)
            prob_inc = 1 / (1 + exp(-log_odds))

            if rand(rng) < prob_inc
                δ[j] = 1
                α[j] = post_mean + sqrt(post_var) * randn(rng)
            else
                δ[j] = 0
                α[j] = 0.0
            end

            ε .-= M_centered[:, j] .* α[j]
        end

        # Sample common σ²_α
        n_inc = sum(δ)
        if n_inc > 0
            ss_α = sum(α[δ .== 1].^2)
            ν_n = 4.0 + n_inc
            s²_n = (4.0 * 0.01 + ss_α) / ν_n
            σ²_α = rscaled_inv_chisq(1, ν_n, s²_n, rng=rng)[1]
        end

        # Sample σ²_e
        ε_curr = y - X * β - M_centered * α
        ν_n = 4.0 + n
        s²_n = (4.0 * var(y) * 0.5 + sum(ε_curr.^2)) / ν_n
        σ²_e = rscaled_inv_chisq(1, ν_n, s²_n, rng=rng)[1]

        # Store
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            α_samples[sample_idx, :] = α
            δ_samples[sample_idx, :] = δ
        end

        verbose && next!(prog)
    end

    α_mean = vec(mean(α_samples, dims=1))
    pip = vec(mean(δ_samples, dims=1))

    gebv = M_centered * α_mean

    p_freq = vec(mean(M, dims=1)) / 2
    σ²_g = 2 * sum(p_freq .* (1 .- p_freq) .* α_mean.^2)
    σ²_e_mean = var(y - X * β - M_centered * α_mean)
    h² = σ²_g / (σ²_g + σ²_e_mean)

    return GenomicPredictionResult(
        :bayesc,
        gebv,
        α_mean,
        β[1],
        σ²_g,
        σ²_e_mean,
        h²,
        converged=true,
        pip=pip
    )
end

# =============================================================================
# BayesCπ
# =============================================================================

"""
    fit(model::BayesCpi, y::AbstractVector, M::AbstractMatrix;
        kwargs...) -> GenomicPredictionResult

Fit BayesCπ model - BayesC with π estimated from data.

# Model
Same as BayesC but π has a Beta prior:
    π ~ Beta(α, β)
"""
function fit(model::BayesCpi, y::AbstractVector{T}, M::AbstractMatrix{T};
             X::Union{Nothing, AbstractMatrix}=nothing,
             niter::Int=50000, burnin::Int=10000, thin::Int=10,
             rng::AbstractRNG=Random.GLOBAL_RNG,
             verbose::Bool=true) where T<:Real

    n, m = size(M)

    if isnothing(X)
        X = ones(T, n, 1)
    end
    p = size(X, 2)

    α_prior = model.α
    β_prior = model.β

    M_centered = M .- mean(M, dims=1)
    M_sq = vec(sum(M_centered.^2, dims=1))

    n_stored = div(niter - burnin, thin)

    α_samples = zeros(T, n_stored, m)
    π_samples = zeros(T, n_stored)

    # Initialize
    β = zeros(T, p)
    α = zeros(T, m)
    δ = zeros(Int, m)
    π = 0.95  # Start with high π (few markers)
    σ²_α = 1.0
    σ²_e = var(y) * 0.5

    ε = y - X * β

    sample_idx = 0
    prog = verbose ? Progress(niter, desc="BayesCπ: ") : nothing

    for iter in 1:niter
        # Sample β
        for j in 1:p
            ε .+= X[:, j] .* β[j]
            lhs = X[:, j]' * X[:, j] / σ²_e
            rhs = X[:, j]' * ε / σ²_e
            β[j] = rhs / lhs + sqrt(1 / lhs) * randn(rng)
            ε .-= X[:, j] .* β[j]
        end

        # Sample δ and α
        for j in 1:m
            if M_sq[j] == 0
                α[j] = 0.0
                δ[j] = 0
                continue
            end

            ε .+= M_centered[:, j] .* α[j]

            Mj_ε = M_centered[:, j]' * ε

            lhs_inc = M_sq[j] / σ²_e + 1 / σ²_α
            rhs_inc = Mj_ε / σ²_e
            post_mean = rhs_inc / lhs_inc
            post_var = 1 / lhs_inc

            log_bf = 0.5 * (log(σ²_α) - log(post_var)) +
                     0.5 * post_mean^2 / post_var

            log_odds = log_bf + log(1 - π) - log(π)
            prob_inc = 1 / (1 + exp(-log_odds))

            if rand(rng) < prob_inc
                δ[j] = 1
                α[j] = post_mean + sqrt(post_var) * randn(rng)
            else
                δ[j] = 0
                α[j] = 0.0
            end

            ε .-= M_centered[:, j] .* α[j]
        end

        # Sample π from Beta posterior
        n_inc = sum(δ)
        n_exc = m - n_inc
        π = rbeta(1, α_prior + n_exc, β_prior + n_inc, rng=rng)[1]

        # Sample σ²_α
        if n_inc > 0
            ss_α = sum(α[δ .== 1].^2)
            ν_n = 4.0 + n_inc
            s²_n = (4.0 * 0.01 + ss_α) / ν_n
            σ²_α = rscaled_inv_chisq(1, ν_n, s²_n, rng=rng)[1]
        end

        # Sample σ²_e
        ε_curr = y - X * β - M_centered * α
        ν_n = 4.0 + n
        s²_n = (4.0 * var(y) * 0.5 + sum(ε_curr.^2)) / ν_n
        σ²_e = rscaled_inv_chisq(1, ν_n, s²_n, rng=rng)[1]

        # Store
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            α_samples[sample_idx, :] = α
            π_samples[sample_idx] = π
        end

        verbose && next!(prog)
    end

    α_mean = vec(mean(α_samples, dims=1))
    π_mean = mean(π_samples)

    gebv = M_centered * α_mean

    p_freq = vec(mean(M, dims=1)) / 2
    σ²_g = 2 * sum(p_freq .* (1 .- p_freq) .* α_mean.^2)
    σ²_e_mean = var(y - X * β - M_centered * α_mean)
    h² = σ²_g / (σ²_g + σ²_e_mean)

    pip = vec(mean(α_samples .!= 0, dims=1))

    return GenomicPredictionResult(
        :bayescpi,
        gebv,
        α_mean,
        β[1],
        σ²_g,
        σ²_e_mean,
        h²,
        converged=true,
        pip=pip
    )
end
