# =============================================================================
# bayesian_vc.jl - Bayesian Variance Component Estimation
# =============================================================================
#
# Bayesian methods for variance component estimation using MCMC.
# These methods provide full posterior distributions rather than point
# estimates, enabling uncertainty quantification.
#
# Reference: Sorensen & Gianola (2002) Ch. 13-14
# =============================================================================

using LinearAlgebra
using Statistics
using Random

# =============================================================================
# Bayesian Result Type
# =============================================================================

"""
    BayesianVCResult{T}

Result of Bayesian variance component estimation.

# Fields
- `variance_samples`: MCMC samples of variance components (n_iter × n_components)
- `effect_samples`: MCMC samples of effects (optional)
- `component_names`: Names of variance components
- `posterior_mean`: Posterior means
- `posterior_sd`: Posterior standard deviations
- `hpd_lower`: Lower HPD bounds
- `hpd_upper`: Upper HPD bounds
- `ess`: Effective sample sizes
- `acceptance_rate`: MH acceptance rates (if applicable)
"""
struct BayesianVCResult{T<:Real}
    variance_samples::Matrix{T}
    effect_samples::Union{Matrix{T}, Nothing}
    component_names::Vector{String}
    posterior_mean::Vector{T}
    posterior_sd::Vector{T}
    hpd_lower::Vector{T}
    hpd_upper::Vector{T}
    ess::Vector{T}
    acceptance_rate::Vector{T}
end

# =============================================================================
# Gibbs Sampler for Linear Mixed Model
# =============================================================================

"""
    gibbs_variance_components(y::AbstractVector, X::AbstractMatrix,
                              Z::AbstractMatrix;
                              A::Union{AbstractMatrix, Nothing}=nothing,
                              prior_ν::Real=3.0, prior_S²::Real=1.0,
                              niter::Int=10000, burnin::Int=1000,
                              thin::Int=1, verbose::Bool=false) -> BayesianVCResult

Gibbs sampling for variance component estimation.

Model: y = Xβ + Zu + e
- β ~ flat or N(0, σ²_β I)
- u | σ²_u ~ N(0, A σ²_u)
- e | σ²_e ~ N(0, I σ²_e)
- σ²_u ~ Scaled-Inv-χ²(ν_u, S²_u)
- σ²_e ~ Scaled-Inv-χ²(ν_e, S²_e)

# Arguments
- `y`: Response vector
- `X`: Fixed effects design matrix
- `Z`: Random effects design matrix
- `A`: Relationship matrix (default: I)
- `prior_ν`: Prior degrees of freedom for variances
- `prior_S²`: Prior scale for variances
- `niter`: Number of MCMC iterations
- `burnin`: Burn-in period
- `thin`: Thinning interval
- `verbose`: Print progress

# Returns
BayesianVCResult with posterior samples and summaries.

# Sampling Algorithm
1. Sample β | u, σ²_e, y from normal
2. Sample u | β, σ²_u, σ²_e, y from normal
3. Sample σ²_u | u from scaled inverse chi-squared
4. Sample σ²_e | β, u, y from scaled inverse chi-squared

# Example
```julia
result = gibbs_variance_components(y, X, Z, niter=20000, burnin=5000)
println("Posterior mean σ²_a: ", result.posterior_mean[1])
println("95% HPD: [", result.hpd_lower[1], ", ", result.hpd_upper[1], "]")
```
"""
function gibbs_variance_components(y::AbstractVector{T}, X::AbstractMatrix{T},
                                   Z::AbstractMatrix{T};
                                   A::Union{AbstractMatrix{T}, Nothing}=nothing,
                                   prior_ν::Real=3.0, prior_S²::Real=1.0,
                                   niter::Int=10000, burnin::Int=1000,
                                   thin::Int=1, verbose::Bool=false) where T<:Real

    n = length(y)
    p = size(X, 2)
    q = size(Z, 2)

    # Default identity relationship matrix
    if isnothing(A)
        A = Matrix{T}(I(q))
        use_identity_A = true
    else
        use_identity_A = A ≈ I(q)
    end

    A_inv = if use_identity_A
        Matrix{T}(I(q))
    else
        inv(A + 1e-8 * I(q))
    end

    # Precompute
    XtX = X' * X
    XtX_inv = inv(XtX + 1e-8 * I(p))
    Xty = X' * y
    ZtZ = Z' * Z
    Zty = Z' * y
    XtZ = X' * Z
    ZtX = Z' * X

    # Initialize
    β = XtX_inv * Xty
    u = zeros(T, q)
    σ²_u = var(y) * 0.3
    σ²_e = var(y) * 0.7

    # Storage
    n_samples = (niter - burnin) ÷ thin
    variance_samples = Matrix{T}(undef, n_samples, 2)
    effect_samples = Matrix{T}(undef, n_samples, p + q)

    sample_idx = 0

    for iter in 1:niter
        # =================================================================
        # Sample β | u, σ²_e, y
        # =================================================================
        # y - Zu ~ N(Xβ, σ²_e I)
        # β | ... ~ N(μ_β, Σ_β) where
        # Σ_β = (X'X/σ²_e)⁻¹ = σ²_e (X'X)⁻¹
        # μ_β = Σ_β X'(y - Zu)/σ²_e = (X'X)⁻¹ X'(y - Zu)

        resid_u = y - Z * u
        μ_β = XtX_inv * (X' * resid_u)
        Σ_β = σ²_e * XtX_inv

        β = sample_mvnormal(μ_β, Σ_β)

        # =================================================================
        # Sample u | β, σ²_u, σ²_e, y
        # =================================================================
        # u | ... ~ N(μ_u, Σ_u) where
        # Σ_u = (Z'Z/σ²_e + A⁻¹/σ²_u)⁻¹
        # μ_u = Σ_u Z'(y - Xβ)/σ²_e

        λ = σ²_e / σ²_u
        Σ_u_inv = ZtZ / σ²_e + A_inv / σ²_u
        Σ_u = inv(Σ_u_inv)

        resid_β = y - X * β
        μ_u = Σ_u * (Z' * resid_β) / σ²_e

        u = sample_mvnormal(μ_u, Σ_u)

        # =================================================================
        # Sample σ²_u | u
        # =================================================================
        # σ²_u ~ Scaled-Inv-χ²(ν + q, (ν S² + u'A⁻¹u)/(ν + q))

        ν_post_u = prior_ν + q
        SS_u = dot(u, A_inv * u)
        S²_post_u = (prior_ν * prior_S² + SS_u) / ν_post_u

        σ²_u = sample_scaled_inv_chisq(ν_post_u, S²_post_u)

        # =================================================================
        # Sample σ²_e | β, u, y
        # =================================================================
        # σ²_e ~ Scaled-Inv-χ²(ν + n, (ν S² + e'e)/(ν + n))

        e = y - X * β - Z * u
        SS_e = dot(e, e)

        ν_post_e = prior_ν + n
        S²_post_e = (prior_ν * prior_S² + SS_e) / ν_post_e

        σ²_e = sample_scaled_inv_chisq(ν_post_e, S²_post_e)

        # Store samples
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            variance_samples[sample_idx, 1] = σ²_u
            variance_samples[sample_idx, 2] = σ²_e
            effect_samples[sample_idx, 1:p] = β
            effect_samples[sample_idx, (p+1):end] = u
        end

        if verbose && iter % 1000 == 0
            println("Iteration $iter: σ²_u = $(round(σ²_u, digits=4)), ",
                    "σ²_e = $(round(σ²_e, digits=4))")
        end
    end

    # Compute summaries
    return compute_bayesian_vc_summary(variance_samples, effect_samples,
                                       ["σ²_u", "σ²_e"])
end

# =============================================================================
# Gibbs Sampler for Animal Model
# =============================================================================

"""
    gibbs_animal_model(y::AbstractVector, X::AbstractMatrix,
                       Z::AbstractMatrix, A::AbstractMatrix;
                       prior_ν_a::Real=3.0, prior_S²_a::Real=1.0,
                       prior_ν_e::Real=3.0, prior_S²_e::Real=1.0,
                       niter::Int=10000, burnin::Int=1000,
                       thin::Int=1) -> BayesianVCResult

Gibbs sampling for the animal model with pedigree.

Model: y = Xβ + Za + e
where a ~ N(0, Aσ²_a) with A the numerator relationship matrix.

# Priors
- σ²_a ~ Scaled-Inv-χ²(ν_a, S²_a)
- σ²_e ~ Scaled-Inv-χ²(ν_e, S²_e)

# Returns
BayesianVCResult with samples of genetic and residual variances.

# Genetic Inference
Posterior samples can be used to:
- Compute posterior distribution of h² = σ²_a/(σ²_a + σ²_e)
- Get breeding value posteriors for each animal
- Perform Bayesian model comparison
"""
function gibbs_animal_model(y::AbstractVector{T}, X::AbstractMatrix{T},
                            Z::AbstractMatrix{T}, A::AbstractMatrix{T};
                            prior_ν_a::Real=3.0, prior_S²_a::Real=1.0,
                            prior_ν_e::Real=3.0, prior_S²_e::Real=1.0,
                            niter::Int=10000, burnin::Int=1000,
                            thin::Int=1) where T<:Real

    # This is essentially the same as gibbs_variance_components
    # but with clearer genetic terminology

    result = gibbs_variance_components(y, X, Z;
                                        A=A,
                                        prior_ν=prior_ν_a,
                                        prior_S²=prior_S²_a,
                                        niter=niter,
                                        burnin=burnin,
                                        thin=thin)

    # Relabel for genetic context
    return BayesianVCResult(
        result.variance_samples,
        result.effect_samples,
        ["σ²_a (genetic)", "σ²_e (residual)"],
        result.posterior_mean,
        result.posterior_sd,
        result.hpd_lower,
        result.hpd_upper,
        result.ess,
        result.acceptance_rate
    )
end

# =============================================================================
# Gibbs Sampler for Multiple Random Effects
# =============================================================================

"""
    gibbs_multiple_random(y::AbstractVector, X::AbstractMatrix,
                          Z_list::Vector{<:AbstractMatrix},
                          A_list::Vector{<:AbstractMatrix};
                          prior_ν::Real=3.0, prior_S²::Real=1.0,
                          niter::Int=10000, burnin::Int=1000,
                          thin::Int=1) -> BayesianVCResult

Gibbs sampling for models with multiple random effects.

Model: y = Xβ + Z₁u₁ + Z₂u₂ + ... + e

# Applications
- Direct + maternal genetic effects
- Animal + permanent environment
- Repeated measures models
"""
function gibbs_multiple_random(y::AbstractVector{T}, X::AbstractMatrix{T},
                               Z_list::Vector{<:AbstractMatrix{T}},
                               A_list::Vector{<:AbstractMatrix{T}};
                               prior_ν::Real=3.0, prior_S²::Real=1.0,
                               niter::Int=10000, burnin::Int=1000,
                               thin::Int=1) where T<:Real

    n = length(y)
    p = size(X, 2)
    n_random = length(Z_list)
    q_vec = [size(Z, 2) for Z in Z_list]
    q_total = sum(q_vec)

    # Precompute A inverses
    A_inv_list = [inv(A + 1e-8 * I(size(A, 1))) for A in A_list]

    # Precompute X'X
    XtX = X' * X
    XtX_inv = inv(XtX + 1e-8 * I(p))
    Xty = X' * y

    # Initialize
    β = XtX_inv * Xty
    u_list = [zeros(T, q) for q in q_vec]
    σ²_list = fill(var(y) / (n_random + 1), n_random)
    σ²_e = var(y) * 0.5

    # Storage
    n_samples = (niter - burnin) ÷ thin
    n_vc = n_random + 1  # Random effects + residual
    variance_samples = Matrix{T}(undef, n_samples, n_vc)

    sample_idx = 0

    for iter in 1:niter
        # Sample β
        resid = y - sum(Z_list[k] * u_list[k] for k in 1:n_random)
        μ_β = XtX_inv * (X' * resid)
        Σ_β = σ²_e * XtX_inv
        β = sample_mvnormal(μ_β, Σ_β)

        # Sample each random effect
        for k in 1:n_random
            Z_k = Z_list[k]
            A_k_inv = A_inv_list[k]
            q_k = q_vec[k]

            # Residual excluding effect k
            resid_k = y - X * β
            for j in 1:n_random
                if j != k
                    resid_k -= Z_list[j] * u_list[j]
                end
            end

            # Posterior for u_k
            ZtZ_k = Z_k' * Z_k
            λ_k = σ²_e / σ²_list[k]
            Σ_uk_inv = ZtZ_k / σ²_e + A_k_inv / σ²_list[k]
            Σ_uk = inv(Σ_uk_inv)
            μ_uk = Σ_uk * (Z_k' * resid_k) / σ²_e

            u_list[k] = sample_mvnormal(μ_uk, Σ_uk)

            # Sample σ²_k
            ν_post = prior_ν + q_k
            SS_k = dot(u_list[k], A_k_inv * u_list[k])
            S²_post = (prior_ν * prior_S² + SS_k) / ν_post
            σ²_list[k] = sample_scaled_inv_chisq(ν_post, S²_post)
        end

        # Sample σ²_e
        e = y - X * β - sum(Z_list[k] * u_list[k] for k in 1:n_random)
        SS_e = dot(e, e)
        ν_post_e = prior_ν + n
        S²_post_e = (prior_ν * prior_S² + SS_e) / ν_post_e
        σ²_e = sample_scaled_inv_chisq(ν_post_e, S²_post_e)

        # Store
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            variance_samples[sample_idx, 1:n_random] = σ²_list
            variance_samples[sample_idx, n_vc] = σ²_e
        end
    end

    # Component names
    comp_names = ["σ²_$k" for k in 1:n_random]
    push!(comp_names, "σ²_e")

    return compute_bayesian_vc_summary(variance_samples, nothing, comp_names)
end

# =============================================================================
# Posterior Analysis of Heritability
# =============================================================================

"""
    posterior_heritability(result::BayesianVCResult) -> NamedTuple

Compute posterior distribution of heritability from variance component samples.

h² = σ²_a / (σ²_a + σ²_e)

# Returns
Named tuple with:
- `samples`: Posterior samples of h²
- `mean`: Posterior mean
- `sd`: Posterior standard deviation
- `median`: Posterior median
- `hpd_lower`, `hpd_upper`: 95% HPD interval
- `prob_h2_gt_05`: P(h² > 0.5)
"""
function posterior_heritability(result::BayesianVCResult{T}) where T<:Real
    σ²_a_samples = result.variance_samples[:, 1]
    σ²_e_samples = result.variance_samples[:, end]

    h²_samples = σ²_a_samples ./ (σ²_a_samples .+ σ²_e_samples)

    n_samples = length(h²_samples)

    # Summary statistics
    h²_mean = mean(h²_samples)
    h²_sd = std(h²_samples)
    h²_median = median(h²_samples)

    # HPD interval
    h²_lower, h²_upper = hpd_interval(h²_samples, 0.95)

    # Probability statements
    prob_h2_gt_05 = mean(h²_samples .> 0.5)
    prob_h2_gt_03 = mean(h²_samples .> 0.3)

    return (
        samples = h²_samples,
        mean = h²_mean,
        sd = h²_sd,
        median = h²_median,
        hpd_lower = h²_lower,
        hpd_upper = h²_upper,
        prob_h2_gt_05 = prob_h2_gt_05,
        prob_h2_gt_03 = prob_h2_gt_03
    )
end

"""
    posterior_genetic_correlation(result1::BayesianVCResult,
                                  result2::BayesianVCResult,
                                  cov_samples::AbstractVector) -> NamedTuple

Compute posterior of genetic correlation between two traits.

r_g = Cov(a₁, a₂) / √(Var(a₁) × Var(a₂))
"""
function posterior_genetic_correlation(σ²_a1_samples::AbstractVector{T},
                                       σ²_a2_samples::AbstractVector{T},
                                       σ_a12_samples::AbstractVector{T}) where T<:Real

    r_g_samples = σ_a12_samples ./ sqrt.(σ²_a1_samples .* σ²_a2_samples)

    # Constrain to [-1, 1]
    r_g_samples = clamp.(r_g_samples, -one(T), one(T))

    return (
        samples = r_g_samples,
        mean = mean(r_g_samples),
        sd = std(r_g_samples),
        median = median(r_g_samples),
        hpd_lower = quantile(r_g_samples, 0.025),
        hpd_upper = quantile(r_g_samples, 0.975)
    )
end

# =============================================================================
# Metropolis-Hastings for Non-conjugate Priors
# =============================================================================

"""
    mh_variance_component(y::AbstractVector, X::AbstractMatrix,
                          Z::AbstractMatrix;
                          prior::Function,
                          proposal_sd::Real=0.1,
                          niter::Int=10000, burnin::Int=1000) -> BayesianVCResult

Metropolis-Hastings for variance components with custom priors.

# Arguments
- `prior`: Function computing log-prior for variance components
- `proposal_sd`: Standard deviation for log-normal proposal

# Use Cases
- Uniform priors on variance components
- Uniform priors on heritability
- Half-Cauchy or half-normal priors
"""
function mh_variance_component(y::AbstractVector{T}, X::AbstractMatrix{T},
                               Z::AbstractMatrix{T};
                               prior::Function=σ² -> 0.0,
                               proposal_sd::Real=0.1,
                               niter::Int=10000, burnin::Int=1000) where T<:Real

    n = length(y)
    p = size(X, 2)
    q = size(Z, 2)

    # Precompute
    XtX = X' * X
    ZtZ = Z' * Z

    # Initialize
    σ²_u = var(y) * 0.3
    σ²_e = var(y) * 0.7

    # Storage
    n_samples = niter - burnin
    variance_samples = Matrix{T}(undef, n_samples, 2)
    n_accept = [0, 0]

    # Current log-likelihood
    function log_likelihood(σ²_u, σ²_e)
        λ = σ²_e / max(σ²_u, 1e-10)
        C = [XtX  X'*Z; Z'*X  ZtZ + λ*I(q)]
        rhs = [X'*y; Z'*y]

        sol = C \ rhs
        β = sol[1:p]
        u = sol[(p+1):end]

        e = y - X * β - Z * u
        SS_e = dot(e, e)
        SS_u = dot(u, u)

        ll = -n/2 * log(2π * σ²_e) - SS_e / (2 * σ²_e)
        ll += -q/2 * log(2π * σ²_u) - SS_u / (2 * σ²_u)

        return ll
    end

    current_ll = log_likelihood(σ²_u, σ²_e)
    current_prior = prior([σ²_u, σ²_e])

    sample_idx = 0

    for iter in 1:niter
        # Propose new σ²_u (log-normal proposal)
        log_σ²_u_prop = log(σ²_u) + proposal_sd * randn()
        σ²_u_prop = exp(log_σ²_u_prop)

        prop_ll = log_likelihood(σ²_u_prop, σ²_e)
        prop_prior = prior([σ²_u_prop, σ²_e])

        # MH acceptance (with Jacobian for log-normal proposal)
        log_α = (prop_ll + prop_prior) - (current_ll + current_prior)
        log_α += log_σ²_u_prop - log(σ²_u)  # Jacobian

        if log(rand()) < log_α
            σ²_u = σ²_u_prop
            current_ll = prop_ll
            current_prior = prop_prior
            n_accept[1] += 1
        end

        # Propose new σ²_e
        log_σ²_e_prop = log(σ²_e) + proposal_sd * randn()
        σ²_e_prop = exp(log_σ²_e_prop)

        prop_ll = log_likelihood(σ²_u, σ²_e_prop)
        prop_prior = prior([σ²_u, σ²_e_prop])

        log_α = (prop_ll + prop_prior) - (current_ll + current_prior)
        log_α += log_σ²_e_prop - log(σ²_e)

        if log(rand()) < log_α
            σ²_e = σ²_e_prop
            current_ll = prop_ll
            current_prior = prop_prior
            n_accept[2] += 1
        end

        # Store
        if iter > burnin
            sample_idx += 1
            variance_samples[sample_idx, 1] = σ²_u
            variance_samples[sample_idx, 2] = σ²_e
        end
    end

    acceptance_rate = n_accept ./ niter

    return compute_bayesian_vc_summary(variance_samples, nothing,
                                       ["σ²_u", "σ²_e"];
                                       acceptance_rate=acceptance_rate)
end

# =============================================================================
# Helper Functions
# =============================================================================

"""
    sample_mvnormal(μ::AbstractVector, Σ::AbstractMatrix) -> Vector

Sample from multivariate normal N(μ, Σ).
"""
function sample_mvnormal(μ::AbstractVector{T}, Σ::AbstractMatrix{T}) where T<:Real
    n = length(μ)

    # Cholesky decomposition
    L = try
        cholesky(Σ).L
    catch
        # Add small regularization if needed
        cholesky(Σ + 1e-6 * I(n)).L
    end

    z = randn(n)
    return μ + L * z
end

"""
    sample_scaled_inv_chisq(ν::Real, S²::Real) -> Real

Sample from Scaled-Inverse-Chi-squared(ν, S²).

If X ~ Inv-χ²(ν), then νS²/X ~ Scaled-Inv-χ²(ν, S²)
"""
function sample_scaled_inv_chisq(ν::Real, S²::Real)
    # Sample from Inv-Gamma(ν/2, νS²/2)
    # Using: If X ~ Gamma(α, β), then 1/X ~ Inv-Gamma(α, β)

    shape = ν / 2
    scale = ν * S² / 2

    # Sample from Gamma
    gamma_sample = sample_gamma(shape, 1.0 / scale)

    return 1.0 / gamma_sample
end

"""
    sample_gamma(shape::Real, rate::Real) -> Real

Sample from Gamma(shape, rate) distribution.
Uses Marsaglia and Tsang's method for shape >= 1.
"""
function sample_gamma(shape::Real, rate::Real)
    if shape < 1
        # Use: if X ~ Gamma(α+1, 1), then X * U^(1/α) ~ Gamma(α, 1)
        return sample_gamma(shape + 1, rate) * rand()^(1/shape)
    end

    # Marsaglia and Tsang's method
    d = shape - 1/3
    c = 1/sqrt(9*d)

    while true
        x = randn()
        v = (1 + c*x)^3

        if v > 0
            u = rand()
            if u < 1 - 0.0331*(x^2)^2 ||
               log(u) < 0.5*x^2 + d*(1 - v + log(v))
                return d * v / rate
            end
        end
    end
end

"""
    hpd_interval(samples::AbstractVector, prob::Real=0.95) -> Tuple

Compute highest posterior density interval.
"""
function hpd_interval(samples::AbstractVector{T}, prob::Real=0.95) where T<:Real
    n = length(samples)
    sorted = sort(samples)

    # Number of samples in interval
    n_in = Int(ceil(prob * n))
    n_out = n - n_in

    # Find shortest interval
    best_width = Inf
    best_lower = sorted[1]
    best_upper = sorted[n]

    for i in 1:(n_out + 1)
        lower = sorted[i]
        upper = sorted[i + n_in - 1]
        width = upper - lower

        if width < best_width
            best_width = width
            best_lower = lower
            best_upper = upper
        end
    end

    return (best_lower, best_upper)
end

"""
    compute_bayesian_vc_summary(variance_samples, effect_samples, component_names;
                                 acceptance_rate=nothing) -> BayesianVCResult

Compute summary statistics from MCMC samples.
"""
function compute_bayesian_vc_summary(variance_samples::Matrix{T},
                                     effect_samples::Union{Matrix{T}, Nothing},
                                     component_names::Vector{String};
                                     acceptance_rate::Union{Vector{<:Real}, Nothing}=nothing) where T<:Real

    n_samples, n_components = size(variance_samples)

    posterior_mean = vec(mean(variance_samples, dims=1))
    posterior_sd = vec(std(variance_samples, dims=1))

    hpd_lower = Vector{T}(undef, n_components)
    hpd_upper = Vector{T}(undef, n_components)
    ess = Vector{T}(undef, n_components)

    for j in 1:n_components
        hpd_lower[j], hpd_upper[j] = hpd_interval(variance_samples[:, j], 0.95)
        ess[j] = compute_ess(variance_samples[:, j])
    end

    if isnothing(acceptance_rate)
        acceptance_rate = ones(T, n_components)  # Gibbs has 100% acceptance
    end

    return BayesianVCResult(
        variance_samples,
        effect_samples,
        component_names,
        posterior_mean,
        posterior_sd,
        hpd_lower,
        hpd_upper,
        ess,
        T.(acceptance_rate)
    )
end

"""
    compute_ess(samples::AbstractVector) -> Real

Compute effective sample size using batch means.
"""
function compute_ess(samples::AbstractVector{T}) where T<:Real
    n = length(samples)

    if n < 10
        return T(n)
    end

    # Use autocorrelation method
    max_lag = min(n ÷ 2, 1000)

    μ = mean(samples)
    σ² = var(samples)

    if σ² ≈ 0
        return T(n)
    end

    # Compute autocorrelations
    sum_acf = 0.0
    for k in 1:max_lag
        acf_k = 0.0
        for t in 1:(n - k)
            acf_k += (samples[t] - μ) * (samples[t + k] - μ)
        end
        acf_k /= ((n - k) * σ²)

        # Stop at first negative autocorrelation
        if acf_k < 0
            break
        end
        sum_acf += acf_k
    end

    ess = n / (1 + 2 * sum_acf)
    return max(one(T), min(T(n), ess))
end

# =============================================================================
# Bayesian Model Comparison
# =============================================================================

"""
    dic(result::BayesianVCResult, y::AbstractVector,
        X::AbstractMatrix, Z::AbstractMatrix) -> Real

Compute Deviance Information Criterion (DIC).

DIC = D̄ + pD

where D̄ is posterior mean deviance and pD is effective number of parameters.
"""
function dic(result::BayesianVCResult{T}, y::AbstractVector{T},
             X::AbstractMatrix{T}, Z::AbstractMatrix{T}) where T<:Real

    n_samples = size(result.variance_samples, 1)
    n = length(y)
    p = size(X, 2)
    q = size(Z, 2)

    # Compute deviance at each sample
    deviances = Vector{T}(undef, n_samples)

    XtX = X' * X
    ZtZ = Z' * Z
    Xty = X' * y
    Zty = Z' * y

    for i in 1:n_samples
        σ²_u = result.variance_samples[i, 1]
        σ²_e = result.variance_samples[i, 2]

        λ = σ²_e / max(σ²_u, 1e-10)

        # Solve MME
        C22 = ZtZ + λ * I(q)
        C22_inv = inv(C22)
        β = (XtX - X'*Z * C22_inv * Z'*X) \ (Xty - X'*Z * (C22_inv * Zty))
        u = C22_inv * (Zty - Z'*X * β)

        e = y - X * β - Z * u

        # Deviance = -2 * log-likelihood
        deviances[i] = n * log(2π * σ²_e) + dot(e, e) / σ²_e
    end

    D_bar = mean(deviances)

    # Deviance at posterior mean
    σ²_u_mean = result.posterior_mean[1]
    σ²_e_mean = result.posterior_mean[2]

    λ_mean = σ²_e_mean / max(σ²_u_mean, 1e-10)
    C22 = ZtZ + λ_mean * I(q)
    C22_inv = inv(C22)
    β_mean = (XtX - X'*Z * C22_inv * Z'*X) \ (Xty - X'*Z * (C22_inv * Zty))
    u_mean = C22_inv * (Zty - Z'*X * β_mean)
    e_mean = y - X * β_mean - Z * u_mean

    D_theta_bar = n * log(2π * σ²_e_mean) + dot(e_mean, e_mean) / σ²_e_mean

    # Effective number of parameters
    pD = D_bar - D_theta_bar

    # DIC
    return D_bar + pD
end

