# =============================================================================
# genetic_variance.jl - Genetic Variance Components
# =============================================================================
#
# Phenotypic variance can be partitioned into genetic and environmental
# components. Understanding these components is essential for breeding programs.
#
# σ²_P = σ²_G + σ²_E
#      = σ²_A + σ²_D + σ²_I + σ²_E
#
# Author: StatisticalLearningGenetics Development Team
# Reference: Falconer & Mackay (1996); Lynch & Walsh (1998)
# =============================================================================

using Statistics
using LinearAlgebra

# =============================================================================
# Variance Component Partitioning
# =============================================================================

"""
    additive_variance(allele_effects::AbstractVector,
                      allele_frequencies::AbstractVector) -> Real

Compute additive genetic variance from allele effects and frequencies.

For a single locus with alleles A₁ and A₂:
    σ²_A = 2pq[a + d(q - p)]²

For multiple loci (assuming linkage equilibrium):
    σ²_A = ∑ 2pᵢqᵢαᵢ²

where αᵢ is the average effect of allele substitution.

# Arguments
- `allele_effects`: Vector of additive effects (α)
- `allele_frequencies`: Vector of minor allele frequencies (p)

# Returns
Additive genetic variance
"""
function additive_variance(allele_effects::AbstractVector{T},
                           allele_frequencies::AbstractVector{T}) where T<:Real
    m = length(allele_effects)
    length(allele_frequencies) == m || throw(DimensionMismatch(
        "allele_effects and allele_frequencies must have same length"
    ))

    σ²_a = 0.0
    for j in 1:m
        p = allele_frequencies[j]
        q = 1 - p
        α = allele_effects[j]
        σ²_a += 2 * p * q * α^2
    end

    return σ²_a
end

"""
    dominance_variance(genotype_values::AbstractMatrix,
                       allele_frequencies::AbstractVector) -> Real

Compute dominance variance.

Dominance variance arises from interactions between alleles at the same locus:
    σ²_D = ∑ (2pqd)²

where d is the dominance deviation.

# Arguments
- `genotype_values`: Matrix of genotypic values (3 rows: AA, Aa, aa)
- `allele_frequencies`: Vector of allele frequencies

# Note
This is simplified; full calculation requires genotypic values.
"""
function dominance_variance(dominance_effects::AbstractVector{T},
                            allele_frequencies::AbstractVector{T}) where T<:Real
    m = length(dominance_effects)
    length(allele_frequencies) == m || throw(DimensionMismatch(
        "dominance_effects and allele_frequencies must have same length"
    ))

    σ²_d = 0.0
    for j in 1:m
        p = allele_frequencies[j]
        q = 1 - p
        d = dominance_effects[j]
        σ²_d += (2 * p * q * d)^2
    end

    return σ²_d
end

"""
    epistatic_variance(σ²_total::Real, σ²_a::Real, σ²_d::Real,
                       σ²_e::Real) -> Real

Estimate epistatic variance as residual genetic variance.

    σ²_I = σ²_P - σ²_A - σ²_D - σ²_E

This is an indirect estimate assuming no other variance components.
"""
function epistatic_variance(σ²_total::Real, σ²_a::Real, σ²_d::Real,
                            σ²_e::Real)
    σ²_i = σ²_total - σ²_a - σ²_d - σ²_e
    return max(0.0, σ²_i)
end

"""
    environmental_variance(σ²_p::Real, σ²_g::Real) -> Real

Compute environmental variance as residual.

    σ²_E = σ²_P - σ²_G
"""
function environmental_variance(σ²_p::Real, σ²_g::Real)
    return max(0.0, σ²_p - σ²_g)
end

# =============================================================================
# Variance from Marker Data
# =============================================================================

"""
    marker_based_variance(marker_effects::AbstractVector,
                          allele_frequencies::AbstractVector) -> Real

Compute genetic variance explained by markers.

    σ²_g = 2 ∑ pⱼqⱼβⱼ²

# Arguments
- `marker_effects`: Estimated marker effects (β)
- `allele_frequencies`: Allele frequencies (p)

# Returns
Genetic variance explained by markers
"""
function marker_based_variance(marker_effects::AbstractVector{T},
                               allele_frequencies::AbstractVector{T}) where T<:Real
    m = length(marker_effects)
    length(allele_frequencies) == m || throw(DimensionMismatch(
        "marker_effects and allele_frequencies must have same length"
    ))

    σ²_g = 0.0
    for j in 1:m
        p = allele_frequencies[j]
        q = 1 - p
        β = marker_effects[j]
        σ²_g += 2 * p * q * β^2
    end

    return σ²_g
end

"""
    partition_genetic_variance(y::AbstractVector, G::AbstractMatrix,
                               D::AbstractMatrix; X::AbstractMatrix=nothing) -> NamedTuple

Partition phenotypic variance into additive and dominance components.

Uses genomic relationship matrices for additive (G) and dominance (D).

# Model
    y = Xβ + g + d + ε
    g ~ N(0, Gσ²_a)
    d ~ N(0, Dσ²_d)
    ε ~ N(0, Iσ²_e)

# Arguments
- `y`: Phenotypes
- `G`: Additive genomic relationship matrix
- `D`: Dominance relationship matrix
- `X`: Fixed effects (default: intercept only)

# Returns
Named tuple with variance components
"""
function partition_genetic_variance(y::AbstractVector{T}, G::AbstractMatrix{T},
                                    D::AbstractMatrix{T};
                                    X::Union{Nothing, AbstractMatrix}=nothing) where T<:Real
    n = length(y)
    size(G) == (n, n) || throw(DimensionMismatch("G must be n × n"))
    size(D) == (n, n) || throw(DimensionMismatch("D must be n × n"))

    if isnothing(X)
        X = ones(T, n, 1)
    end

    # Simplified estimation using moment-based approach
    # Full implementation would use REML

    # Project out fixed effects
    P = I(n) - X * inv(X' * X) * X'
    y_adj = P * y

    # Estimate variance components using quadratic forms
    # This is a simplified method of moments estimator
    y_var = var(y_adj)

    # Use regression on GRM diagonal for rough estimates
    G_diag_centered = diag(G) .- mean(diag(G))
    D_diag_centered = diag(D) .- mean(diag(D))

    # Rough estimates (would need proper GREML for accuracy)
    σ²_a = max(0, cov(y_adj.^2, diag(G)) / var(diag(G)))
    σ²_d = max(0, cov(y_adj.^2, diag(D)) / var(diag(D)))
    σ²_e = max(0, y_var - σ²_a - σ²_d)

    σ²_p = σ²_a + σ²_d + σ²_e

    return (
        σ²_a = σ²_a,
        σ²_d = σ²_d,
        σ²_e = σ²_e,
        σ²_p = σ²_p,
        h²_narrow = σ²_a / σ²_p,
        H²_broad = (σ²_a + σ²_d) / σ²_p
    )
end

# =============================================================================
# Variance Explained by QTL
# =============================================================================

"""
    qtl_variance(effect::Real, maf::Real) -> Real

Compute variance explained by a single QTL.

    Var(QTL) = 2pq × β²

where β is the additive effect and p is the minor allele frequency.

# Arguments
- `effect`: Additive effect (β)
- `maf`: Minor allele frequency
"""
function qtl_variance(effect::Real, maf::Real)
    0 < maf ≤ 0.5 || throw(DomainError(maf, "MAF must be in (0, 0.5]"))
    p = maf
    q = 1 - p
    return 2 * p * q * effect^2
end

"""
    proportion_variance_explained(qtl_var::Real, total_var::Real) -> Real

Compute proportion of variance explained by a QTL.

    PVE = σ²_QTL / σ²_P
"""
function proportion_variance_explained(qtl_var::Real, total_var::Real)
    total_var > 0 || throw(DomainError(total_var, "Total variance must be positive"))
    return qtl_var / total_var
end

"""
    effect_from_pve(pve::Real, maf::Real, σ²_p::Real) -> Real

Compute allele effect from proportion of variance explained.

    β = √(PVE × σ²_P / (2pq))

# Arguments
- `pve`: Proportion of variance explained
- `maf`: Minor allele frequency
- `σ²_p`: Phenotypic variance

# Returns
Additive effect size
"""
function effect_from_pve(pve::Real, maf::Real, σ²_p::Real)
    0 < pve < 1 || throw(DomainError(pve, "PVE must be in (0, 1)"))
    0 < maf ≤ 0.5 || throw(DomainError(maf, "MAF must be in (0, 0.5]"))
    σ²_p > 0 || throw(DomainError(σ²_p, "σ²_p must be positive"))

    p = maf
    q = 1 - p
    return sqrt(pve * σ²_p / (2 * p * q))
end

# =============================================================================
# Genetic Architecture Metrics
# =============================================================================

"""
    polygenicity(effect_sizes::AbstractVector, σ²_g::Real) -> Real

Estimate polygenicity - proportion of variants explaining variance.

Uses Gini coefficient or similar measure of effect size distribution.
High polygenicity = many small effects; low = few large effects.
"""
function polygenicity(effect_sizes::AbstractVector{T}, σ²_g::Real) where T<:Real
    m = length(effect_sizes)
    if m == 0 || σ²_g == 0
        return 0.0
    end

    # Compute variance contribution of each marker
    var_per_marker = effect_sizes.^2

    # Normalize
    var_per_marker ./= sum(var_per_marker)

    # Compute effective number of markers
    # Using Shannon entropy: exp(H) where H = -∑p log(p)
    var_per_marker_pos = var_per_marker[var_per_marker .> 0]
    entropy = -sum(var_per_marker_pos .* log.(var_per_marker_pos))

    effective_n = exp(entropy)

    # Polygenicity as fraction of markers
    return effective_n / m
end

"""
    genetic_architecture_summary(effect_sizes::AbstractVector,
                                 maf::AbstractVector, σ²_p::Real) -> NamedTuple

Summarize genetic architecture from effect sizes.

# Returns
Named tuple with:
- `n_effects`: Number of non-zero effects
- `largest_effect`: Maximum effect size
- `largest_pve`: PVE for largest effect
- `total_pve`: Total variance explained
- `mean_effect`: Mean absolute effect
- `median_effect`: Median absolute effect
"""
function genetic_architecture_summary(effect_sizes::AbstractVector{T},
                                      maf::AbstractVector{T},
                                      σ²_p::Real) where T<:Real
    m = length(effect_sizes)
    length(maf) == m || throw(DimensionMismatch(
        "effect_sizes and maf must have same length"
    ))

    abs_effects = abs.(effect_sizes)
    nonzero_idx = findall(abs_effects .> 1e-10)

    if isempty(nonzero_idx)
        return (
            n_effects = 0,
            largest_effect = 0.0,
            largest_pve = 0.0,
            total_pve = 0.0,
            mean_effect = 0.0,
            median_effect = 0.0
        )
    end

    # Variance explained by each marker
    var_explained = [2 * maf[j] * (1 - maf[j]) * effect_sizes[j]^2 for j in 1:m]
    total_var_explained = sum(var_explained)

    largest_idx = argmax(abs_effects)
    largest_effect = abs_effects[largest_idx]
    largest_pve = var_explained[largest_idx] / σ²_p

    return (
        n_effects = length(nonzero_idx),
        largest_effect = largest_effect,
        largest_pve = largest_pve,
        total_pve = total_var_explained / σ²_p,
        mean_effect = mean(abs_effects[nonzero_idx]),
        median_effect = median(abs_effects[nonzero_idx])
    )
end
