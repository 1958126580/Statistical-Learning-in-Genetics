# =============================================================================
# gblup.jl - Genomic Best Linear Unbiased Prediction
# =============================================================================
#
# GBLUP (Genomic BLUP) extends traditional BLUP by using marker-based
# genomic relationships instead of pedigree-based relationships.
#
# GBLUP is equivalent to RR-BLUP (Ridge Regression BLUP) where marker
# effects have a common prior variance.
#
# Author: StatisticalLearningGenetics Development Team
# Reference: VanRaden (2008); Meuwissen et al. (2001)
# =============================================================================

using LinearAlgebra
using Statistics

# =============================================================================
# GBLUP Implementation
# =============================================================================

"""
    fit(::Type{GBLUP}, y::AbstractVector, M::AbstractMatrix;
        X::Union{Nothing, AbstractMatrix}=nothing,
        G::Union{Nothing, AbstractMatrix}=nothing,
        σ²_g::Union{Nothing, Real}=nothing,
        σ²_e::Union{Nothing, Real}=nothing,
        method::Symbol=:reml) -> GenomicPredictionResult

Fit a GBLUP model for genomic prediction.

# Model
    y = Xβ + g + ε
    g ~ N(0, Gσ²_g)
    ε ~ N(0, Iσ²_e)

where G is the genomic relationship matrix.

# Equivalence
GBLUP is equivalent to:
1. RR-BLUP: Ridge regression on marker effects
2. SNP-BLUP: BLUP with marker effects as random

The GEBV can be computed either way:
- GBLUP: GEBV = GZu where u solves MME
- RR-BLUP: GEBV = Mα̂ where α̂ are marker effects

# Arguments
- `y`: Phenotypes (n × 1)
- `M`: Marker matrix (n × m), coded 0/1/2
- `X`: Fixed effects design (default: intercept only)
- `G`: Pre-computed GRM (default: compute from M)
- `σ²_g`: Genetic variance (if known)
- `σ²_e`: Residual variance (if known)
- `method`: Variance estimation method (:reml, :ml)

# Returns
`GenomicPredictionResult` with:
- `gebv`: Genomic estimated breeding values
- `marker_effects`: Estimated marker effects (from back-solving)
- `σ²_g`, `σ²_e`: Variance components
- `h²`: Heritability estimate

# Example
```julia
# Simulated data
n, m = 500, 10000
M = rand(0:2, n, m)
β_true = randn(m) .* (rand(m) .< 0.01)  # 1% QTL
y = M * β_true + randn(n)

# Fit GBLUP
result = fit(GBLUP, y, M)
gebv = result.gebv
cor(gebv, M * β_true)  # Prediction accuracy
```

# Reference
VanRaden (2008); Habier et al. (2007)
"""
function fit(::Type{GBLUP}, y::AbstractVector{T}, M::AbstractMatrix{T};
             X::Union{Nothing, AbstractMatrix}=nothing,
             G::Union{Nothing, AbstractMatrix}=nothing,
             σ²_g::Union{Nothing, Real}=nothing,
             σ²_e::Union{Nothing, Real}=nothing,
             method::Symbol=:reml) where T<:Real

    n, m = size(M)
    length(y) == n || throw(DimensionMismatch("y must have $n elements"))

    # Default fixed effects: intercept only
    if isnothing(X)
        X = ones(T, n, 1)
    end
    p = size(X, 2)

    # Compute GRM if not provided
    if isnothing(G)
        G = genomic_relationship_matrix(M)
    end
    size(G) == (n, n) || throw(DimensionMismatch("G must be $n × $n"))

    # Random effects design for animal model
    Z = Matrix{T}(I, n, n)

    # Estimate variance components if not provided
    if isnothing(σ²_g) || isnothing(σ²_e)
        result = fit_lmm(y, X, Z, G=G, method=method)
        σ²_g = result.σ²_u
        σ²_e = result.σ²_e
        β = result.β
        g = result.u
        converged = result.converged
    else
        # Use known variances
        λ = σ²_e / σ²_g
        G_inv = inv(Symmetric(G))

        # Henderson's MME
        C11 = X' * X
        C12 = X' * Z
        C22 = Z' * Z + λ * G_inv

        rhs1 = X' * y
        rhs2 = Z' * y

        C = [C11 C12; C12' C22]
        rhs = [rhs1; rhs2]

        solution = C \ rhs
        β = solution[1:p]
        g = solution[(p+1):end]
        converged = true
    end

    # GEBVs are the random effects
    gebv = g

    # Back-solve for marker effects
    # α̂ = M'(MM')⁻¹g × scaling
    # Simplified: α̂ = M'G⁻¹g / m × 2Σpq
    p_freq = vec(mean(M, dims=1)) / 2
    q_freq = 1 .- p_freq
    scale = 2 * sum(p_freq .* q_freq)

    G_inv = inv(Symmetric(G))
    marker_effects = (M' * G_inv * gebv) / scale

    # Fitted values
    fitted = X * β + gebv
    residuals = y - fitted

    # Heritability
    h² = σ²_g / (σ²_g + σ²_e)

    # Intercept
    intercept = β[1]

    return GenomicPredictionResult(
        :gblup,
        gebv,
        marker_effects,
        intercept,
        σ²_g,
        σ²_e,
        h²,
        converged=converged
    )
end

# Convenience method
fit(::GBLUP, y::AbstractVector, M::AbstractMatrix; kwargs...) =
    fit(GBLUP, y, M; kwargs...)

# =============================================================================
# RR-BLUP (Ridge Regression BLUP)
# =============================================================================

"""
    rrblup(y::AbstractVector, M::AbstractMatrix;
           X::Union{Nothing, AbstractMatrix}=nothing,
           λ::Union{Nothing, Real}=nothing) -> GenomicPredictionResult

RR-BLUP: Ridge regression formulation of GBLUP.

Directly estimates marker effects with ridge penalty:
    α̂ = (M'M + λI)⁻¹M'(y - Xβ̂)

# Relationship to GBLUP
- RR-BLUP and GBLUP give identical GEBVs
- RR-BLUP estimates marker effects directly
- GBLUP estimates genomic breeding values

# Arguments
- `y`: Phenotypes
- `M`: Centered/standardized marker matrix
- `X`: Fixed effects
- `λ`: Ridge penalty (default: estimated via REML)

# Returns
GenomicPredictionResult
"""
function rrblup(y::AbstractVector{T}, M::AbstractMatrix{T};
                X::Union{Nothing, AbstractMatrix}=nothing,
                λ::Union{Nothing, Real}=nothing) where T<:Real

    n, m = size(M)

    if isnothing(X)
        X = ones(T, n, 1)
    end
    p = size(X, 2)

    # Center marker matrix
    M_means = vec(mean(M, dims=1))
    M_centered = M .- M_means'

    # If λ not provided, estimate via cross-validation or REML
    if isnothing(λ)
        # Use GCV to estimate λ
        cv_result = ridge_gcv(M_centered, y .- mean(y))
        λ = cv_result.λ_opt
    end

    # Solve RR-BLUP
    # Step 1: Estimate fixed effects
    β = X \ y

    # Step 2: Estimate marker effects
    y_adj = y - X * β
    MtM = M_centered' * M_centered
    Mty = M_centered' * y_adj

    α = (MtM + λ * I(m)) \ Mty

    # GEBVs
    gebv = M_centered * α

    # Variance components (approximate)
    σ²_α = var(α)
    σ²_e = var(y_adj - gebv)
    p_freq = vec(mean(M, dims=1)) / 2
    σ²_g = σ²_α * 2 * sum(p_freq .* (1 .- p_freq))

    h² = σ²_g / (σ²_g + σ²_e)

    return GenomicPredictionResult(
        :rrblup,
        gebv,
        α,
        β[1],
        σ²_g,
        σ²_e,
        h²,
        converged=true
    )
end

# =============================================================================
# SNP-BLUP
# =============================================================================

"""
    snp_blup(y::AbstractVector, M::AbstractMatrix;
             X::Union{Nothing, AbstractMatrix}=nothing,
             σ²_α::Real=1.0, σ²_e::Real=1.0) -> GenomicPredictionResult

SNP-BLUP: BLUP with marker effects as random.

# Model
    y = Xβ + Mα + ε
    α ~ N(0, Iσ²_α)
    ε ~ N(0, Iσ²_e)

# Arguments
- `y`: Phenotypes
- `M`: Marker matrix (centered)
- `X`: Fixed effects
- `σ²_α`: Prior variance for marker effects
- `σ²_e`: Residual variance
"""
function snp_blup(y::AbstractVector{T}, M::AbstractMatrix{T};
                  X::Union{Nothing, AbstractMatrix}=nothing,
                  σ²_α::Real=1.0, σ²_e::Real=1.0) where T<:Real

    n, m = size(M)

    if isnothing(X)
        X = ones(T, n, 1)
    end
    p = size(X, 2)

    # Variance ratio
    λ = σ²_e / σ²_α

    # Center M
    M_means = vec(mean(M, dims=1))
    M_centered = M .- M_means'

    # Henderson's MME for SNP-BLUP
    # [X'X    X'M       ] [β]   [X'y]
    # [M'X    M'M + λI  ] [α] = [M'y]

    XtX = X' * X
    XtM = X' * M_centered
    MtM = M_centered' * M_centered

    Xty = X' * y
    Mty = M_centered' * y

    C = [XtX XtM; XtM' (MtM + λ * I(m))]
    rhs = [Xty; Mty]

    solution = C \ rhs
    β = solution[1:p]
    α = solution[(p+1):end]

    # GEBV
    gebv = M_centered * α

    # Genetic variance from marker effects
    p_freq = vec(mean(M, dims=1)) / 2
    σ²_g = 2 * sum(p_freq .* (1 .- p_freq) .* α.^2)

    h² = σ²_g / (σ²_g + σ²_e)

    return GenomicPredictionResult(
        :snpblup,
        gebv,
        α,
        β[1],
        σ²_g,
        σ²_e,
        h²,
        converged=true
    )
end

# =============================================================================
# Prediction from GBLUP
# =============================================================================

"""
    predict(result::GenomicPredictionResult, M_new::AbstractMatrix) -> Vector

Predict GEBVs for new individuals using marker effects.

# Arguments
- `result`: Fitted GBLUP/RR-BLUP result
- `M_new`: Marker matrix for new individuals (n_new × m)

# Returns
Predicted GEBVs for new individuals
"""
function predict(result::GenomicPredictionResult, M_new::AbstractMatrix{T}) where T<:Real
    m = length(result.marker_effects)
    size(M_new, 2) == m || throw(DimensionMismatch(
        "M_new must have $m columns"
    ))

    # Center markers (assuming same mean as training)
    M_centered = M_new .- mean(M_new, dims=1)

    # GEBV = M × α
    gebv_new = M_centered * result.marker_effects

    return gebv_new
end

"""
    predict_with_grm(result::GenomicPredictionResult, G_train::AbstractMatrix,
                     G_new::AbstractMatrix, gebv_train::AbstractVector) -> Vector

Predict GEBVs for new individuals using GRM-based prediction.

For individuals with markers but no phenotypes:
    GEBV_new = G_new_train × G_train⁻¹ × GEBV_train

# Arguments
- `result`: Fitted GBLUP result
- `G_train`: GRM for training individuals (n × n)
- `G_new`: GRM between new and training (n_new × n)
- `gebv_train`: GEBVs for training individuals
"""
function predict_with_grm(result::GenomicPredictionResult,
                          G_train::AbstractMatrix{T},
                          G_new::AbstractMatrix{T},
                          gebv_train::AbstractVector{T}) where T<:Real
    G_train_inv = inv(Symmetric(G_train))
    return G_new * G_train_inv * gebv_train
end

# =============================================================================
# GBLUP Accuracy Metrics
# =============================================================================

"""
    gblup_accuracy(gebv::AbstractVector, tbv::AbstractVector) -> NamedTuple

Compute prediction accuracy for GBLUP.

# Arguments
- `gebv`: Genomic estimated breeding values
- `tbv`: True breeding values (for simulations) or DRP (for validation)

# Returns
Named tuple with accuracy metrics
"""
function gblup_accuracy(gebv::AbstractVector{T},
                        tbv::AbstractVector{T}) where T<:Real
    length(gebv) == length(tbv) || throw(DimensionMismatch(
        "gebv and tbv must have same length"
    ))

    # Correlation (accuracy)
    r = cor(gebv, tbv)

    # Regression slope (should be ≈ 1)
    slope = cov(gebv, tbv) / var(gebv)

    # Bias
    bias = mean(tbv) - mean(gebv)

    # Mean squared error
    mse = mean((gebv - tbv).^2)

    return (
        accuracy = r,
        slope = slope,
        bias = bias,
        mse = mse,
        reliability = r^2
    )
end
