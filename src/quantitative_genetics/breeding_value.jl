# =============================================================================
# breeding_value.jl - Breeding Value Estimation and Analysis
# =============================================================================
#
# Breeding value (BV) represents the sum of additive allelic effects that an
# individual passes to its offspring. Accurate BV estimation is the core
# objective of genetic evaluation programs.
#
# True BV: a = ∑ αᵢ (sum of allelic effects)
# EBV: â = prediction of a from phenotypic data
#
# Author: StatisticalLearningGenetics Development Team
# Reference: Falconer & Mackay (1996); Mrode (2014)
# =============================================================================

using Statistics
using LinearAlgebra

# =============================================================================
# Core Breeding Value Functions
# =============================================================================

"""
    breeding_value(allele_effects::AbstractVector, genotype::AbstractVector) -> Real

Compute true breeding value from allelic effects.

    BV = ∑ αⱼgⱼ

where αⱼ is the additive effect of allele j and gⱼ is the genotype (0, 1, 2).

# Arguments
- `allele_effects`: Vector of additive effects (α)
- `genotype`: Genotype vector (0, 1, 2 coding)

# Returns
True breeding value
"""
function breeding_value(allele_effects::AbstractVector{T},
                        genotype::AbstractVector) where T<:Real
    length(allele_effects) == length(genotype) ||
        throw(DimensionMismatch("allele_effects and genotype must have same length"))

    return sum(allele_effects .* genotype)
end

"""
    estimated_breeding_value(y::AbstractVector, A::AbstractMatrix,
                             h²::Real; μ::Union{Nothing, Real}=nothing) -> Vector

Compute estimated breeding values (EBVs) using selection index theory.

For individuals with own phenotypes and related individuals:
    EBV = h² × A × (A + (1-h²)/h² × I)⁻¹ × (y - μ)

# Arguments
- `y`: Phenotypes
- `A`: Relationship matrix
- `h²`: Heritability
- `μ`: Population mean (default: mean of y)

# Returns
Vector of EBVs

# Note
This is a simplified estimator. For accurate EBV, use BLUP with proper
fixed effects and variance components.
"""
function estimated_breeding_value(y::AbstractVector{T}, A::AbstractMatrix{T},
                                  h²::Real; μ::Union{Nothing, Real}=nothing) where T<:Real
    n = length(y)
    size(A) == (n, n) || throw(DimensionMismatch("A must be n × n"))
    0 ≤ h² ≤ 1 || throw(DomainError(h², "h² must be in [0, 1]"))

    if isnothing(μ)
        μ = mean(y)
    end

    if h² == 0
        return zeros(T, n)
    end

    # λ = (1 - h²) / h²
    λ = (1 - h²) / h²

    # Selection index
    # EBV = h² × A × (A + λI)⁻¹ × (y - μ)
    coef_matrix = A + λ * I(n)
    ebv = h² * A * (coef_matrix \ (y .- μ))

    return ebv
end

"""
    accuracy_ebv(pev::Real, σ²_a::Real) -> Real

Compute accuracy of an EBV from prediction error variance.

    r = √(1 - PEV/σ²_a)

# Arguments
- `pev`: Prediction error variance
- `σ²_a`: Additive genetic variance

# Returns
Accuracy (correlation between EBV and true BV)
"""
function accuracy_ebv(pev::Real, σ²_a::Real)
    pev >= 0 || throw(DomainError(pev, "PEV must be non-negative"))
    σ²_a > 0 || throw(DomainError(σ²_a, "σ²_a must be positive"))

    ratio = pev / σ²_a
    if ratio >= 1
        return 0.0
    end

    return sqrt(1 - ratio)
end

"""
    accuracy_from_n_records(n::Int, h²::Real) -> Real

Approximate accuracy from number of own records.

For n repeated records on same individual:
    r ≈ √(n × h² / (1 + (n-1) × t))

where t is repeatability (≥ h²). Assumes t = h² (lower bound).

# Arguments
- `n`: Number of records
- `h²`: Heritability
"""
function accuracy_from_n_records(n::Int, h²::Real)
    n > 0 || throw(DomainError(n, "n must be positive"))
    0 ≤ h² ≤ 1 || throw(DomainError(h², "h² must be in [0, 1]"))

    # Assuming repeatability = heritability
    t = h²
    return sqrt(n * h² / (1 + (n - 1) * t))
end

"""
    accuracy_from_progeny(n_progeny::Int, h²::Real;
                          relationship::Real=0.5) -> Real

Approximate accuracy from progeny performance.

For n half-sib progeny (relationship = 0.25):
    r ≈ √(n × relationship² × h² / (relationship² × n × h² + (1 - h²)))

# Arguments
- `n_progeny`: Number of progeny
- `h²`: Heritability
- `relationship`: Relationship to parent (0.5 for offspring)
"""
function accuracy_from_progeny(n_progeny::Int, h²::Real;
                               relationship::Real=0.5)
    n_progeny > 0 || throw(DomainError(n_progeny, "n_progeny must be positive"))
    0 ≤ h² ≤ 1 || throw(DomainError(h², "h² must be in [0, 1]"))

    a = relationship
    numerator = n_progeny * a^2 * h²
    denominator = a^2 * n_progeny * h² + (1 - h²)

    return sqrt(numerator / denominator)
end

# =============================================================================
# Selection Response
# =============================================================================

"""
    selection_response(i::Real, r::Real, σ_a::Real) -> Real

Compute expected genetic response to selection (breeder's equation).

    R = i × r × σ_a

# Arguments
- `i`: Selection intensity (standardized selection differential)
- `r`: Accuracy of selection
- `σ_a`: Additive genetic standard deviation

# Returns
Expected response per generation

# Example
```julia
# Select top 10% (i ≈ 1.755), accuracy = 0.7, σ_a = 10
R = selection_response(1.755, 0.7, 10.0)  # R ≈ 12.3 units per generation
```
"""
function selection_response(i::Real, r::Real, σ_a::Real)
    return i * r * σ_a
end

"""
    selection_intensity(p::Real) -> Real

Compute selection intensity for truncation selection.

For selecting the top p fraction:
    i = φ(z_p) / p

where z_p is the truncation point and φ is the standard normal PDF.

# Arguments
- `p`: Proportion selected (0 < p < 1)

# Returns
Selection intensity

# Common Values
- p = 0.50: i ≈ 0.80
- p = 0.20: i ≈ 1.40
- p = 0.10: i ≈ 1.76
- p = 0.05: i ≈ 2.06
- p = 0.01: i ≈ 2.67
"""
function selection_intensity(p::Real)
    0 < p < 1 || throw(DomainError(p, "p must be in (0, 1)"))

    # Truncation point
    z = qnorm(1 - p)

    # i = φ(z) / p
    i = dnorm(z) / p

    return i
end

"""
    genetic_gain_per_year(R::Real, L::Real) -> Real

Compute genetic gain per year.

    ΔG/year = R / L

where L is the generation interval.

# Arguments
- `R`: Response per generation
- `L`: Generation interval (years)
"""
function genetic_gain_per_year(R::Real, L::Real)
    L > 0 || throw(DomainError(L, "Generation interval must be positive"))
    return R / L
end

# =============================================================================
# Mendelian Sampling
# =============================================================================

"""
    mendelian_sampling_variance(σ²_a::Real, F_sire::Real, F_dam::Real) -> Real

Compute Mendelian sampling variance for an individual.

    Var(MS) = 0.5 × (1 - 0.5(F_s + F_d)) × σ²_a

# Arguments
- `σ²_a`: Additive genetic variance
- `F_sire`: Inbreeding coefficient of sire
- `F_dam`: Inbreeding coefficient of dam

# Returns
Mendelian sampling variance
"""
function mendelian_sampling_variance(σ²_a::Real, F_sire::Real, F_dam::Real)
    0 ≤ F_sire ≤ 1 || throw(DomainError(F_sire, "F_sire must be in [0, 1]"))
    0 ≤ F_dam ≤ 1 || throw(DomainError(F_dam, "F_dam must be in [0, 1]"))

    return 0.5 * (1 - 0.5 * (F_sire + F_dam)) * σ²_a
end

"""
    parent_average(ebv_sire::Real, ebv_dam::Real) -> Real

Compute parent average breeding value.

    PA = (EBV_sire + EBV_dam) / 2
"""
function parent_average(ebv_sire::Real, ebv_dam::Real)
    return (ebv_sire + ebv_dam) / 2
end

"""
    mendelian_sampling_term(ebv::Real, pa::Real) -> Real

Compute Mendelian sampling term.

    MS = EBV - PA

This represents the deviation from parent average due to Mendelian sampling.
"""
function mendelian_sampling_term(ebv::Real, pa::Real)
    return ebv - pa
end

# =============================================================================
# EBV Validation
# =============================================================================

"""
    ebv_validation(ebv_young::AbstractVector, ebv_proven::AbstractVector) -> NamedTuple

Validate EBV by comparing young bull predictions to proven bull EBVs.

# Arguments
- `ebv_young`: EBVs predicted when animals were young
- `ebv_proven`: EBVs based on progeny performance

# Returns
Named tuple with validation statistics:
- `correlation`: Correlation between young and proven EBVs
- `regression`: Regression slope (should be ≈ 1)
- `bias`: Mean difference (should be ≈ 0)
"""
function ebv_validation(ebv_young::AbstractVector{T},
                        ebv_proven::AbstractVector{T}) where T<:Real
    n = length(ebv_young)
    length(ebv_proven) == n || throw(DimensionMismatch(
        "ebv_young and ebv_proven must have same length"
    ))

    # Correlation
    r = cor(ebv_young, ebv_proven)

    # Regression of proven on young
    # proven = β₀ + β₁ × young
    mean_young = mean(ebv_young)
    mean_proven = mean(ebv_proven)

    slope = cov(ebv_young, ebv_proven) / var(ebv_young)
    intercept = mean_proven - slope * mean_young

    # Bias
    bias = mean_proven - mean_young

    # Dispersion
    # If slope < 1: young EBVs are over-dispersed
    # If slope > 1: young EBVs are under-dispersed

    return (
        correlation = r,
        slope = slope,
        intercept = intercept,
        bias = bias,
        n = n
    )
end

"""
    reliabilty_from_accuracy(r::Real) -> Real

Convert accuracy to reliability.

    REL = r²
"""
function reliability_from_accuracy(r::Real)
    0 ≤ r ≤ 1 || throw(DomainError(r, "Accuracy must be in [0, 1]"))
    return r^2
end

"""
    accuracy_from_reliability(rel::Real) -> Real

Convert reliability to accuracy.

    r = √REL
"""
function accuracy_from_reliability(rel::Real)
    0 ≤ rel ≤ 1 || throw(DomainError(rel, "Reliability must be in [0, 1]"))
    return sqrt(rel)
end
