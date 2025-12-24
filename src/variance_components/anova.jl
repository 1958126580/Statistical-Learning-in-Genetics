# =============================================================================
# anova.jl - ANOVA-based Variance Component Estimation
# =============================================================================
#
# ANOVA (Analysis of Variance) methods for estimating variance components
# in balanced and unbalanced designs. These are the classical methods
# based on expected mean squares.
#
# Reference: Sorensen & Gianola (2002) Ch. 1-2; Searle et al. (1992)
# =============================================================================

using Statistics
using LinearAlgebra

# =============================================================================
# ANOVA Types
# =============================================================================

"""
    ANOVAResult

Result of ANOVA-based variance component estimation.

# Fields
- `variance_components`: Estimated variance components
- `component_names`: Names of variance components
- `mean_squares`: Mean squares from ANOVA
- `expected_mean_squares`: Expected mean squares (coefficients)
- `df`: Degrees of freedom
- `f_statistics`: F-statistics for testing
- `p_values`: P-values for F-tests
- `negative_estimates`: Whether any estimates were negative (set to 0)
"""
struct ANOVAResult{T<:Real}
    variance_components::Vector{T}
    component_names::Vector{String}
    mean_squares::Vector{T}
    expected_mean_squares::Matrix{T}
    df::Vector{Int}
    f_statistics::Vector{T}
    p_values::Vector{T}
    negative_estimates::Vector{Bool}
end

# =============================================================================
# One-Way Random Effects ANOVA
# =============================================================================

"""
    anova_oneway(y::AbstractVector, groups::AbstractVector) -> ANOVAResult

Estimate variance components using one-way random effects ANOVA.

Model: yᵢⱼ = μ + αᵢ + εᵢⱼ

where αᵢ ~ N(0, σ²_α) and εᵢⱼ ~ N(0, σ²_e)

# Arguments
- `y`: Response vector
- `groups`: Group/factor labels (categorical)

# Returns
ANOVAResult with:
- σ²_α: Between-group variance
- σ²_e: Within-group (residual) variance

# Method
Uses method of moments based on expected mean squares:
- E[MSA] = σ²_e + n₀σ²_α
- E[MSE] = σ²_e

where n₀ is the average group size (or exact size for balanced designs).

# Example
```julia
y = [2.1, 2.3, 2.2, 3.1, 3.2, 2.9, 4.0, 4.2, 4.1]
groups = [1, 1, 1, 2, 2, 2, 3, 3, 3]
result = anova_oneway(y, groups)
println("Between-group variance: ", result.variance_components[1])
println("Residual variance: ", result.variance_components[2])
```

# Reference
Sorensen & Gianola (2002) Section 1.5
"""
function anova_oneway(y::AbstractVector{T}, groups::AbstractVector) where T<:Real
    n = length(y)
    unique_groups = unique(groups)
    a = length(unique_groups)  # Number of groups

    # Create group mapping
    group_map = Dict(g => i for (i, g) in enumerate(unique_groups))
    group_idx = [group_map[g] for g in groups]

    # Compute group sizes and means
    n_i = zeros(Int, a)
    group_sums = zeros(T, a)

    for (i, g) in enumerate(group_idx)
        n_i[g] += 1
        group_sums[g] += y[i]
    end

    group_means = group_sums ./ n_i
    grand_mean = mean(y)

    # Sum of squares
    SSA = sum(n_i[g] * (group_means[g] - grand_mean)^2 for g in 1:a)
    SSE = sum((y[i] - group_means[group_idx[i]])^2 for i in 1:n)
    SST = sum((y[i] - grand_mean)^2 for i in 1:n)

    # Degrees of freedom
    df_A = a - 1
    df_E = n - a
    df_T = n - 1

    # Mean squares
    MSA = SSA / df_A
    MSE = SSE / df_E

    # Coefficient n₀ for unbalanced designs
    n0 = (n - sum(n_i.^2) / n) / (a - 1)

    # Variance component estimates
    σ²_e = MSE
    σ²_α = (MSA - MSE) / n0

    # Handle negative variance estimate
    negative_α = σ²_α < 0
    if negative_α
        σ²_α = zero(T)
    end

    # F-statistic and p-value
    F_stat = MSA / MSE
    # p_value = 1 - cdf(FDist(df_A, df_E), F_stat)
    # Approximate p-value using normal approximation for large df
    p_value = compute_f_pvalue(F_stat, df_A, df_E)

    # Expected mean squares matrix
    # E[MSA] = σ²_e + n₀*σ²_α
    # E[MSE] = σ²_e
    EMS = [n0 1.0; 0.0 1.0]

    return ANOVAResult(
        [σ²_α, σ²_e],
        ["σ²_α (between)", "σ²_e (within)"],
        [MSA, MSE],
        EMS,
        [df_A, df_E],
        [F_stat],
        [p_value],
        [negative_α, false]
    )
end

# =============================================================================
# Two-Way Random Effects ANOVA
# =============================================================================

"""
    anova_twoway(y::AbstractVector, factor_a::AbstractVector,
                 factor_b::AbstractVector; interaction::Bool=true) -> ANOVAResult

Estimate variance components using two-way random effects ANOVA.

Model (with interaction):
    yᵢⱼₖ = μ + αᵢ + βⱼ + (αβ)ᵢⱼ + εᵢⱼₖ

Model (without interaction):
    yᵢⱼₖ = μ + αᵢ + βⱼ + εᵢⱼₖ

# Arguments
- `y`: Response vector
- `factor_a`: First factor levels
- `factor_b`: Second factor levels
- `interaction`: Include interaction term (default: true)

# Returns
ANOVAResult with variance components for each random effect.
"""
function anova_twoway(y::AbstractVector{T}, factor_a::AbstractVector,
                      factor_b::AbstractVector; interaction::Bool=true) where T<:Real
    n = length(y)

    # Unique levels
    levels_a = unique(factor_a)
    levels_b = unique(factor_b)
    a = length(levels_a)
    b = length(levels_b)

    # Create mappings
    map_a = Dict(l => i for (i, l) in enumerate(levels_a))
    map_b = Dict(l => i for (i, l) in enumerate(levels_b))

    idx_a = [map_a[fa] for fa in factor_a]
    idx_b = [map_b[fb] for fb in factor_b]

    # Cell counts and sums
    n_cell = zeros(Int, a, b)
    cell_sums = zeros(T, a, b)

    for i in 1:n
        ia, ib = idx_a[i], idx_b[i]
        n_cell[ia, ib] += 1
        cell_sums[ia, ib] += y[i]
    end

    # Marginal totals
    n_a = vec(sum(n_cell, dims=2))
    n_b = vec(sum(n_cell, dims=1))
    sum_a = vec(sum(cell_sums, dims=2))
    sum_b = vec(sum(cell_sums, dims=1))

    # Means
    grand_mean = mean(y)
    mean_a = sum_a ./ n_a
    mean_b = sum_b ./ n_b
    cell_means = cell_sums ./ max.(n_cell, 1)

    # Sum of squares
    SSA = sum(n_a[i] * (mean_a[i] - grand_mean)^2 for i in 1:a)
    SSB = sum(n_b[j] * (mean_b[j] - grand_mean)^2 for j in 1:b)

    if interaction
        # Interaction sum of squares
        SSAB = 0.0
        for i in 1:a, j in 1:b
            if n_cell[i, j] > 0
                expected = grand_mean + (mean_a[i] - grand_mean) + (mean_b[j] - grand_mean)
                SSAB += n_cell[i, j] * (cell_means[i, j] - expected)^2
            end
        end

        # Residual sum of squares
        SSE = 0.0
        for k in 1:n
            ia, ib = idx_a[k], idx_b[k]
            SSE += (y[k] - cell_means[ia, ib])^2
        end

        # Degrees of freedom
        df_A = a - 1
        df_B = b - 1
        df_AB = (a - 1) * (b - 1)
        df_E = n - a * b

        # Mean squares
        MSA = SSA / df_A
        MSB = SSB / df_B
        MSAB = SSAB / df_AB
        MSE = SSE / max(df_E, 1)

        # Balanced design coefficients (approximate for unbalanced)
        n_per_cell = n / (a * b)

        # Variance estimates
        σ²_e = MSE
        σ²_ab = (MSAB - MSE) / n_per_cell
        σ²_α = (MSA - MSAB) / (b * n_per_cell)
        σ²_β = (MSB - MSAB) / (a * n_per_cell)

        # Handle negative estimates
        negative = [σ²_α < 0, σ²_β < 0, σ²_ab < 0, false]
        σ²_α = max(zero(T), σ²_α)
        σ²_β = max(zero(T), σ²_β)
        σ²_ab = max(zero(T), σ²_ab)

        # F-statistics
        F_A = MSA / MSAB
        F_B = MSB / MSAB
        F_AB = MSAB / MSE

        p_A = compute_f_pvalue(F_A, df_A, df_AB)
        p_B = compute_f_pvalue(F_B, df_B, df_AB)
        p_AB = compute_f_pvalue(F_AB, df_AB, df_E)

        return ANOVAResult(
            [σ²_α, σ²_β, σ²_ab, σ²_e],
            ["σ²_α", "σ²_β", "σ²_αβ", "σ²_e"],
            [MSA, MSB, MSAB, MSE],
            zeros(T, 4, 4),  # Simplified EMS
            [df_A, df_B, df_AB, df_E],
            [F_A, F_B, F_AB],
            [p_A, p_B, p_AB],
            negative
        )
    else
        # No interaction model
        SSE = sum((y[i] - mean_a[idx_a[i]] - mean_b[idx_b[i]] + grand_mean)^2 for i in 1:n)

        df_A = a - 1
        df_B = b - 1
        df_E = n - a - b + 1

        MSA = SSA / df_A
        MSB = SSB / df_B
        MSE = SSE / max(df_E, 1)

        # Variance estimates (simplified)
        σ²_e = MSE
        σ²_α = (MSA - MSE) / (n / a)
        σ²_β = (MSB - MSE) / (n / b)

        negative = [σ²_α < 0, σ²_β < 0, false]
        σ²_α = max(zero(T), σ²_α)
        σ²_β = max(zero(T), σ²_β)

        F_A = MSA / MSE
        F_B = MSB / MSE

        p_A = compute_f_pvalue(F_A, df_A, df_E)
        p_B = compute_f_pvalue(F_B, df_B, df_E)

        return ANOVAResult(
            [σ²_α, σ²_β, σ²_e],
            ["σ²_α", "σ²_β", "σ²_e"],
            [MSA, MSB, MSE],
            zeros(T, 3, 3),
            [df_A, df_B, df_E],
            [F_A, F_B],
            [p_A, p_B],
            negative
        )
    end
end

# =============================================================================
# Nested (Hierarchical) Design ANOVA
# =============================================================================

"""
    anova_nested(y::AbstractVector, factor_a::AbstractVector,
                 factor_b::AbstractVector) -> ANOVAResult

Estimate variance components for nested (hierarchical) design.

Model: yᵢⱼₖ = μ + αᵢ + βⱼ(ᵢ) + εᵢⱼₖ

where β is nested within α (e.g., animals within herds).

# Arguments
- `y`: Response vector
- `factor_a`: Primary factor (e.g., herd)
- `factor_b`: Nested factor (e.g., animal within herd)

# Applications in Genetics
- Sires nested within breeds
- Animals nested within families
- Litters nested within dams
"""
function anova_nested(y::AbstractVector{T}, factor_a::AbstractVector,
                      factor_b::AbstractVector) where T<:Real
    n = length(y)

    # Create unique identifiers for nested factor
    nested_ids = [(a, b) for (a, b) in zip(factor_a, factor_b)]
    unique_nested = unique(nested_ids)

    levels_a = unique(factor_a)
    a = length(levels_a)
    b_total = length(unique_nested)  # Total number of nested groups

    # Map to indices
    map_a = Dict(l => i for (i, l) in enumerate(levels_a))
    map_nested = Dict(l => i for (i, l) in enumerate(unique_nested))

    idx_a = [map_a[fa] for fa in factor_a]
    idx_nested = [map_nested[nb] for nb in nested_ids]

    # Group means and counts
    n_nested = zeros(Int, b_total)
    sum_nested = zeros(T, b_total)

    for i in 1:n
        n_nested[idx_nested[i]] += 1
        sum_nested[idx_nested[i]] += y[i]
    end

    mean_nested = sum_nested ./ max.(n_nested, 1)

    # Factor A means
    n_a = zeros(Int, a)
    sum_a = zeros(T, a)
    for i in 1:n
        n_a[idx_a[i]] += 1
        sum_a[idx_a[i]] += y[i]
    end
    mean_a = sum_a ./ n_a
    grand_mean = mean(y)

    # Count nested groups per level of A
    b_per_a = zeros(Int, a)
    for (fa, _) in unique_nested
        b_per_a[map_a[fa]] += 1
    end

    # Sum of squares
    SSA = sum(n_a[i] * (mean_a[i] - grand_mean)^2 for i in 1:a)

    # SS for B nested within A
    SSB_A = 0.0
    for (j, (fa, _)) in enumerate(unique_nested)
        ia = map_a[fa]
        SSB_A += n_nested[j] * (mean_nested[j] - mean_a[ia])^2
    end

    # Residual SS
    SSE = sum((y[i] - mean_nested[idx_nested[i]])^2 for i in 1:n)

    # Degrees of freedom
    df_A = a - 1
    df_B_A = b_total - a  # B nested within A
    df_E = n - b_total

    # Mean squares
    MSA = SSA / max(df_A, 1)
    MSB_A = SSB_A / max(df_B_A, 1)
    MSE = SSE / max(df_E, 1)

    # Coefficient approximations
    n0_within = (n - sum(n_nested.^2) / n) / max(df_B_A, 1)
    n0_between = n / b_total  # Approximate

    # Variance estimates
    σ²_e = MSE
    σ²_β = (MSB_A - MSE) / n0_within
    σ²_α = (MSA - MSB_A) / (n0_between * (b_total / a))

    negative = [σ²_α < 0, σ²_β < 0, false]
    σ²_α = max(zero(T), σ²_α)
    σ²_β = max(zero(T), σ²_β)

    # F-statistics
    F_A = MSA / MSB_A
    F_B_A = MSB_A / MSE

    p_A = compute_f_pvalue(F_A, df_A, df_B_A)
    p_B_A = compute_f_pvalue(F_B_A, df_B_A, df_E)

    return ANOVAResult(
        [σ²_α, σ²_β, σ²_e],
        ["σ²_α (between groups)", "σ²_β(α) (nested)", "σ²_e (within)"],
        [MSA, MSB_A, MSE],
        zeros(T, 3, 3),
        [df_A, df_B_A, df_E],
        [F_A, F_B_A],
        [p_A, p_B_A],
        negative
    )
end

# =============================================================================
# Sire Model ANOVA (Animal Breeding Application)
# =============================================================================

"""
    anova_sire_model(y::AbstractVector, sire::AbstractVector;
                     dam::Union{AbstractVector, Nothing}=nothing) -> NamedTuple

Estimate genetic variance components using sire model ANOVA.

Sire model: yᵢⱼ = μ + sᵢ + εᵢⱼ

Sire-Dam model: yᵢⱼₖ = μ + sᵢ + dⱼ(ᵢ) + εᵢⱼₖ

# Arguments
- `y`: Phenotypic values
- `sire`: Sire identifiers
- `dam`: Dam identifiers (optional, for sire-dam model)

# Returns
Named tuple with:
- `σ²_s`: Sire variance (= σ²_a / 4 for half-sibs)
- `σ²_e`: Residual variance
- `h²`: Heritability estimate (4 × σ²_s / (σ²_s + σ²_e))
- `se_h²`: Standard error of heritability

# Genetic Interpretation
Under half-sib assumption:
- σ²_s = Cov(half-sibs) = σ²_a / 4
- h² = 4σ²_s / σ²_total

# Example
```julia
# Simulated half-sib design
sires = repeat(1:10, inner=20)  # 10 sires, 20 offspring each
y = randn(200) .+ 0.5 .* randn(10)[sires]  # h² ≈ 0.5

result = anova_sire_model(y, sires)
println("Heritability: ", result.h²)
```
"""
function anova_sire_model(y::AbstractVector{T}, sire::AbstractVector;
                          dam::Union{AbstractVector, Nothing}=nothing) where T<:Real

    if isnothing(dam)
        # Simple sire model (half-sib design)
        result = anova_oneway(y, sire)

        σ²_s = result.variance_components[1]
        σ²_e = result.variance_components[2]
        σ²_total = σ²_s + σ²_e

        # Heritability from sire variance
        # σ²_s = σ²_a / 4 for half-sibs
        h² = 4 * σ²_s / σ²_total
        h² = clamp(h², zero(T), one(T))

        # Approximate SE of heritability
        # Using delta method approximation
        n_sires = length(unique(sire))
        k = length(y) / n_sires  # Average progeny per sire
        se_h² = approximate_heritability_se(h², n_sires, k)

        return (
            σ²_s = σ²_s,
            σ²_e = σ²_e,
            σ²_a = 4 * σ²_s,
            h² = h²,
            se_h² = se_h²,
            anova_result = result
        )
    else
        # Sire-dam model (nested design)
        result = anova_nested(y, sire, dam)

        σ²_s = result.variance_components[1]
        σ²_d = result.variance_components[2]
        σ²_e = result.variance_components[3]
        σ²_total = σ²_s + σ²_d + σ²_e

        # Genetic variances
        # σ²_s = σ²_a / 4
        # σ²_d = σ²_a / 4 + σ²_dominance / 4 (for full-sibs within dam)
        σ²_a_sire = 4 * σ²_s

        # Heritability from sire component (conservative, unbiased by dominance)
        h²_sire = 4 * σ²_s / σ²_total
        h²_sire = clamp(h²_sire, zero(T), one(T))

        # Full-sib heritability (may include dominance)
        h²_dam = 4 * σ²_d / σ²_total

        n_sires = length(unique(sire))
        k = length(y) / n_sires
        se_h² = approximate_heritability_se(h²_sire, n_sires, k)

        return (
            σ²_s = σ²_s,
            σ²_d = σ²_d,
            σ²_e = σ²_e,
            σ²_a = σ²_a_sire,
            h²_sire = h²_sire,
            h²_dam = h²_dam,
            se_h² = se_h²,
            anova_result = result
        )
    end
end

# =============================================================================
# Helper Functions
# =============================================================================

"""
    compute_f_pvalue(F::Real, df1::Int, df2::Int) -> Real

Compute p-value for F-statistic using approximation.
"""
function compute_f_pvalue(F::T, df1::Int, df2::Int) where T<:Real
    # Use Wilson-Hilferty approximation for F distribution
    # This is an approximation; for exact values use Distributions.jl
    if F <= 0 || df1 <= 0 || df2 <= 0
        return one(T)
    end

    # Transform to approximate standard normal
    a = df2 / (df2 + df1 * F)

    if df1 == 1
        # Special case: sqrt(F) is t-distributed
        t = sqrt(F)
        # Approximate using normal for large df2
        if df2 > 30
            return 2 * (1 - pnorm(t))
        end
    end

    # General approximation using beta function properties
    # F ~ F(df1, df2) => X = df1*F/(df1*F + df2) ~ Beta(df1/2, df2/2)
    x = df1 * F / (df1 * F + df2)

    # Very rough normal approximation for p-value
    # Better to use proper F distribution from Distributions.jl
    z = sqrt(2 * F) - sqrt(2 * df1 - 1)
    p = 1 - pnorm(abs(z))

    return clamp(p, zero(T), one(T))
end

"""
    pnorm(z::Real) -> Real

Standard normal CDF approximation.
"""
function pnorm(z::T) where T<:Real
    # Abramowitz and Stegun approximation
    if z < 0
        return 1 - pnorm(-z)
    end

    b1 = 0.319381530
    b2 = -0.356563782
    b3 = 1.781477937
    b4 = -1.821255978
    b5 = 1.330274429
    p = 0.2316419

    t = 1 / (1 + p * z)
    t2 = t * t
    t3 = t2 * t
    t4 = t3 * t
    t5 = t4 * t

    pdf_z = exp(-z^2 / 2) / sqrt(2π)

    return 1 - pdf_z * (b1*t + b2*t2 + b3*t3 + b4*t4 + b5*t5)
end

"""
    approximate_heritability_se(h²::Real, n_sires::Int, k::Real) -> Real

Approximate standard error of heritability estimate.

Uses formula from Becker (1984) for balanced half-sib design.
"""
function approximate_heritability_se(h²::T, n_sires::Int, k::Real) where T<:Real
    # Robertson (1959) / Becker (1984) approximation
    # SE(h²) ≈ 4 * sqrt(2 * (1 + (k-1)t)² * (1 - t)² / (k * (k-1) * (s-1)))
    # where t = h²/4 is the intraclass correlation

    t = h² / 4
    s = n_sires

    if k <= 1 || s <= 1
        return T(Inf)
    end

    numerator = 2 * (1 + (k - 1) * t)^2 * (1 - t)^2
    denominator = k * (k - 1) * (s - 1)

    se_t = sqrt(numerator / denominator)
    se_h² = 4 * se_t

    return se_h²
end

"""
    intraclass_correlation(y::AbstractVector, groups::AbstractVector) -> NamedTuple

Compute intraclass correlation coefficient (ICC).

The ICC measures the proportion of total variance attributable
to between-group differences.

    ICC = σ²_between / (σ²_between + σ²_within)
"""
function intraclass_correlation(y::AbstractVector{T}, groups::AbstractVector) where T<:Real
    result = anova_oneway(y, groups)

    σ²_between = result.variance_components[1]
    σ²_within = result.variance_components[2]

    icc = σ²_between / (σ²_between + σ²_within)

    # Confidence interval using Fisher's z transformation
    n = length(y)
    k = length(unique(groups))
    n_per_group = n / k

    # Approximate SE
    se_icc = sqrt(2 * (1 - icc)^2 * (1 + (n_per_group - 1) * icc)^2 /
                  (n_per_group * (n_per_group - 1) * (k - 1)))

    return (
        icc = icc,
        se = se_icc,
        σ²_between = σ²_between,
        σ²_within = σ²_within
    )
end

