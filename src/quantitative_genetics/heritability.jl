# =============================================================================
# heritability.jl - Heritability and Genetic Parameters
# =============================================================================
#
# Heritability (h²) measures the proportion of phenotypic variance due to
# additive genetic effects. It is central to breeding and quantitative genetics.
#
# h² = σ²_a / σ²_p = σ²_a / (σ²_a + σ²_e)
#
# Author: StatisticalLearningGenetics Development Team
# Reference: Falconer & Mackay (1996); Lynch & Walsh (1998)
# =============================================================================

using Statistics
using LinearAlgebra

# =============================================================================
# Heritability Estimation
# =============================================================================

"""
    heritability(σ²_a::Real, σ²_e::Real) -> Real

Compute narrow-sense heritability.

    h² = σ²_a / (σ²_a + σ²_e)

# Arguments
- `σ²_a`: Additive genetic variance
- `σ²_e`: Residual (environmental) variance

# Returns
Heritability estimate (between 0 and 1)

# Example
```julia
h2 = heritability(0.3, 0.7)  # h² = 0.3
```
"""
function heritability(σ²_a::Real, σ²_e::Real)
    σ²_a >= 0 || throw(DomainError(σ²_a, "σ²_a must be non-negative"))
    σ²_e >= 0 || throw(DomainError(σ²_e, "σ²_e must be non-negative"))

    σ²_p = σ²_a + σ²_e
    if σ²_p == 0
        return 0.0
    end

    return σ²_a / σ²_p
end

"""
    heritability(var_result::VarianceComponentResult) -> Real

Extract heritability from variance component estimation result.
"""
function heritability(var_result::VarianceComponentResult)
    return var_result.h²
end

"""
    broad_sense_heritability(σ²_g::Real, σ²_e::Real) -> Real

Compute broad-sense heritability (H²).

    H² = σ²_g / σ²_p

where σ²_g includes all genetic variance (additive + dominance + epistasis).
"""
function broad_sense_heritability(σ²_g::Real, σ²_e::Real)
    σ²_g >= 0 || throw(DomainError(σ²_g, "σ²_g must be non-negative"))
    σ²_e >= 0 || throw(DomainError(σ²_e, "σ²_e must be non-negative"))

    σ²_p = σ²_g + σ²_e
    if σ²_p == 0
        return 0.0
    end

    return σ²_g / σ²_p
end

# =============================================================================
# Heritability from Regression
# =============================================================================

"""
    heritability_parent_offspring(y_parent::AbstractVector,
                                  y_offspring::AbstractVector) -> NamedTuple

Estimate heritability from parent-offspring regression.

For mid-parent/offspring regression:
    h² = b_PO (regression slope)

For single parent/offspring:
    h² = 2 × b_PO

# Arguments
- `y_parent`: Parent phenotypes (or mid-parent values)
- `y_offspring`: Offspring phenotypes

# Returns
Named tuple with:
- `h²`: Heritability estimate
- `se`: Standard error
- `slope`: Regression slope
- `r`: Correlation
"""
function heritability_parent_offspring(y_parent::AbstractVector{T},
                                        y_offspring::AbstractVector{T};
                                        mid_parent::Bool=true) where T<:Real
    n = length(y_parent)
    length(y_offspring) == n || throw(DimensionMismatch(
        "Parent and offspring vectors must have same length"
    ))

    # Regression slope
    cov_po = cov(y_parent, y_offspring)
    var_p = var(y_parent)

    slope = cov_po / var_p

    # Correlation
    r = cor(y_parent, y_offspring)

    # Standard error of slope
    var_y = var(y_offspring)
    mse = var_y * (1 - r^2) * (n - 1) / (n - 2)
    se_slope = sqrt(mse / (var_p * (n - 1)))

    # Heritability
    if mid_parent
        h² = slope  # Mid-parent regression gives h² directly
        se_h² = se_slope
    else
        h² = 2 * slope  # Single parent regression
        se_h² = 2 * se_slope
    end

    # Bound to [0, 1]
    h² = clamp(h², 0.0, 1.0)

    return (h² = h², se = se_h², slope = slope, r = r)
end

"""
    heritability_full_sib(y::AbstractVector, family::AbstractVector{Int}) -> NamedTuple

Estimate heritability from full-sib analysis (ANOVA method).

Uses the intraclass correlation among full-sibs:
    t = σ²_b / (σ²_b + σ²_w)

where σ²_b = between-family variance, σ²_w = within-family variance.

For full sibs: h² = 2t (assuming no dominance)
                h² < 2t (with dominance, 2t estimates broad-sense H²)

# Arguments
- `y`: Phenotypes
- `family`: Family (group) identifiers

# Returns
Named tuple with heritability estimate and components
"""
function heritability_full_sib(y::AbstractVector{T},
                               family::AbstractVector{Int}) where T<:Real
    n = length(y)
    length(family) == n || throw(DimensionMismatch("y and family must have same length"))

    families = unique(family)
    k = length(families)

    # Family means and sizes
    family_means = Dict{Int, T}()
    family_sizes = Dict{Int, Int}()

    for f in families
        idx = findall(==(f), family)
        family_means[f] = mean(y[idx])
        family_sizes[f] = length(idx)
    end

    # Grand mean
    ȳ = mean(y)

    # Between-family sum of squares
    SS_b = sum(family_sizes[f] * (family_means[f] - ȳ)^2 for f in families)

    # Within-family sum of squares
    SS_w = sum((y[i] - family_means[family[i]])^2 for i in 1:n)

    # Mean squares
    MS_b = SS_b / (k - 1)
    MS_w = SS_w / (n - k)

    # Variance components
    n_harmonic = k / sum(1/family_sizes[f] for f in families)
    σ²_b = (MS_b - MS_w) / n_harmonic
    σ²_b = max(0.0, σ²_b)  # Can't be negative
    σ²_w = MS_w

    # Intraclass correlation
    t = σ²_b / (σ²_b + σ²_w)

    # Heritability
    h² = 2 * t  # Assumes no dominance

    # Standard error (approximate)
    n_avg = n / k
    se_t = sqrt(2 * (1 - t)^2 * (1 + (n_avg - 1)*t)^2 /
                ((n_avg - 1) * (n - k) * k))
    se_h² = 2 * se_t

    return (
        h² = clamp(h², 0.0, 1.0),
        se = se_h²,
        t = t,
        σ²_between = σ²_b,
        σ²_within = σ²_w
    )
end

"""
    heritability_half_sib(y::AbstractVector, sire::AbstractVector{Int}) -> NamedTuple

Estimate heritability from half-sib analysis.

For half-sibs (same sire, different dams):
    t = σ²_s / (σ²_s + σ²_w)
    h² = 4t (sire variance = σ²_a / 4)

# Arguments
- `y`: Phenotypes
- `sire`: Sire identifiers
"""
function heritability_half_sib(y::AbstractVector{T},
                                sire::AbstractVector{Int}) where T<:Real
    # Same as full-sib but h² = 4t instead of 2t
    result = heritability_full_sib(y, sire)

    h² = 4 * result.t
    se_h² = 4 * (result.se / 2)  # Adjust SE

    return (
        h² = clamp(h², 0.0, 1.0),
        se = se_h²,
        t = result.t,
        σ²_sire = result.σ²_between,
        σ²_within = result.σ²_within
    )
end

# =============================================================================
# Repeatability
# =============================================================================

"""
    repeatability(y::AbstractVector, individual::AbstractVector{Int}) -> NamedTuple

Estimate repeatability from repeated measurements.

Repeatability r sets an upper bound on heritability:
    r = (σ²_g + σ²_pe) / σ²_p ≥ h²

where σ²_pe is permanent environmental variance.

# Arguments
- `y`: Phenotypes (multiple records per individual)
- `individual`: Individual identifiers

# Returns
Named tuple with repeatability and variance components
"""
function repeatability(y::AbstractVector{T},
                       individual::AbstractVector{Int}) where T<:Real
    # Same intraclass correlation calculation as full-sib
    result = heritability_full_sib(y, individual)

    return (
        r = result.t,
        se = result.se / 2,  # SE for r, not h²
        σ²_individual = result.σ²_between,
        σ²_residual = result.σ²_within
    )
end

# =============================================================================
# Genetic Correlations
# =============================================================================

"""
    genetic_correlation(σ_a12::Real, σ²_a1::Real, σ²_a2::Real) -> Real

Compute genetic correlation between two traits.

    r_a = σ_a12 / √(σ²_a1 × σ²_a2)

# Arguments
- `σ_a12`: Additive genetic covariance
- `σ²_a1`: Additive variance for trait 1
- `σ²_a2`: Additive variance for trait 2
"""
function genetic_correlation(σ_a12::Real, σ²_a1::Real, σ²_a2::Real)
    σ²_a1 > 0 || throw(DomainError(σ²_a1, "σ²_a1 must be positive"))
    σ²_a2 > 0 || throw(DomainError(σ²_a2, "σ²_a2 must be positive"))

    return σ_a12 / sqrt(σ²_a1 * σ²_a2)
end

"""
    phenotypic_correlation(y1::AbstractVector, y2::AbstractVector) -> Real

Compute phenotypic correlation between two traits.
"""
function phenotypic_correlation(y1::AbstractVector{T},
                                 y2::AbstractVector{T}) where T<:Real
    return cor(y1, y2)
end

"""
    genetic_covariance_components(G::AbstractMatrix) -> NamedTuple

Extract variance and correlation components from a genetic covariance matrix.

# Arguments
- `G`: Genetic covariance matrix (t × t for t traits)

# Returns
Named tuple with:
- `variances`: Diagonal (genetic variances)
- `covariances`: Off-diagonal (genetic covariances)
- `correlations`: Genetic correlation matrix
"""
function genetic_covariance_components(G::AbstractMatrix{T}) where T<:Real
    n = size(G, 1)
    size(G, 2) == n || throw(DimensionMismatch("G must be square"))

    variances = diag(G)
    sds = sqrt.(variances)

    correlations = zeros(T, n, n)
    for i in 1:n
        for j in 1:n
            if sds[i] > 0 && sds[j] > 0
                correlations[i, j] = G[i, j] / (sds[i] * sds[j])
            elseif i == j
                correlations[i, j] = 1.0
            end
        end
    end

    # Extract covariances (upper triangle)
    covariances = Dict{Tuple{Int,Int}, T}()
    for i in 1:n
        for j in (i+1):n
            covariances[(i, j)] = G[i, j]
        end
    end

    return (
        variances = variances,
        covariances = covariances,
        correlations = correlations
    )
end

# =============================================================================
# Heritability Confidence Intervals
# =============================================================================

"""
    heritability_ci(h²::Real, se::Real; level::Real=0.95,
                    method::Symbol=:normal) -> Tuple{Real, Real}

Compute confidence interval for heritability.

# Arguments
- `h²`: Point estimate
- `se`: Standard error
- `level`: Confidence level (default: 0.95)
- `method`: CI method (:normal, :logit)

# Returns
Tuple (lower, upper) bounds

# Methods
- `:normal`: h² ± z × SE (may exceed [0,1])
- `:logit`: Transform to logit scale, compute CI, back-transform
"""
function heritability_ci(h²::Real, se::Real; level::Real=0.95,
                         method::Symbol=:normal)
    α = 1 - level
    z = qnorm(1 - α/2)

    if method == :normal
        lower = h² - z * se
        upper = h² + z * se
        # Truncate to [0, 1]
        lower = max(0.0, lower)
        upper = min(1.0, upper)

    elseif method == :logit
        # Logit transform
        if h² <= 0 || h² >= 1
            return (max(0.0, h² - z*se), min(1.0, h² + z*se))
        end

        logit_h² = log(h² / (1 - h²))
        # SE on logit scale (delta method)
        se_logit = se / (h² * (1 - h²))

        logit_lower = logit_h² - z * se_logit
        logit_upper = logit_h² + z * se_logit

        # Back-transform
        lower = 1 / (1 + exp(-logit_lower))
        upper = 1 / (1 + exp(-logit_upper))

    else
        throw(ArgumentError("method must be :normal or :logit"))
    end

    return (lower, upper)
end

# =============================================================================
# SNP-Based Heritability
# =============================================================================

"""
    snp_heritability(y::AbstractVector, G::AbstractMatrix;
                     X::Union{Nothing, AbstractMatrix}=nothing) -> NamedTuple

Estimate SNP-based heritability using GREML.

SNP heritability (h²_SNP) represents the proportion of phenotypic variance
explained by genome-wide SNPs. This is typically lower than pedigree-based
heritability due to imperfect LD with causal variants.

# Model
    y = Xβ + g + ε
    g ~ N(0, Gσ²_g)
    ε ~ N(0, Iσ²_e)

# Arguments
- `y`: Phenotypes
- `G`: Genomic relationship matrix
- `X`: Fixed effects design (default: intercept only)

# Returns
Named tuple with h²_SNP and variance components
"""
function snp_heritability(y::AbstractVector{T}, G::AbstractMatrix{T};
                          X::Union{Nothing, AbstractMatrix}=nothing) where T<:Real
    n = length(y)
    size(G) == (n, n) || throw(DimensionMismatch("G must be n × n"))

    if isnothing(X)
        X = ones(T, n, 1)
    end

    # Use simple animal model with G as relationship matrix
    result = fit_lmm(y, X, Matrix{T}(I, n, n), G=G)

    h²_snp = heritability(result.σ²_u, result.σ²_e)

    return (
        h²_snp = h²_snp,
        σ²_g = result.σ²_u,
        σ²_e = result.σ²_e,
        converged = result.converged
    )
end
