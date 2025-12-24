# =============================================================================
# blup.jl - Best Linear Unbiased Prediction (BLUP)
# =============================================================================
#
# BLUP provides optimal predictions of random effects (e.g., breeding values)
# in linear mixed models. Together with BLUE for fixed effects, BLUP forms
# the foundation of modern genetic evaluation.
#
# Key properties:
# - Minimizes prediction error variance among linear unbiased predictors
# - Accounts for genetic relationships among individuals
# - Properly weights information from relatives
#
# Author: StatisticalLearningGenetics Development Team
# Reference: Henderson (1984); Sorensen & Gianola (2019), Chapter 6
# =============================================================================

using LinearAlgebra
using Statistics

# =============================================================================
# Core BLUP Functions
# =============================================================================

"""
    blup(y::AbstractVector, X::AbstractMatrix, Z::AbstractMatrix,
         A::AbstractMatrix, σ²_a::Real, σ²_e::Real) -> NamedTuple

Compute BLUP of random effects (breeding values) in a mixed model.

# Model
    y = Xβ + Za + ε
    a ~ N(0, Aσ²_a)
    ε ~ N(0, Iσ²_e)

# BLUP Properties
1. Unbiased: E[â - a] = 0
2. Best linear: Minimizes E[(â - a)'(â - a)] among linear predictors
3. Shrinkage: â = PA * ŷ where P is a shrinkage factor

# Arguments
- `y`: Phenotype vector (n × 1)
- `X`: Fixed effects design matrix (n × p)
- `Z`: Random effects design matrix (n × q)
- `A`: Relationship matrix (q × q)
- `σ²_a`: Additive genetic variance
- `σ²_e`: Residual variance

# Returns
Named tuple with:
- `β`: BLUE of fixed effects
- `a`: BLUP of breeding values
- `se_β`: Standard errors of β
- `se_a`: Standard errors of a (prediction error SD)
- `accuracy`: Accuracy of each BLUP (correlation between â and a)
- `reliability`: Reliability = accuracy² (proportion of variance explained)

# Example
```julia
# Animal model for genetic evaluation
y = phenotypes
X = ones(n, 1)  # Just mean
Z = I(n)        # Each animal has random effect
A = compute_relationship_matrix(pedigree)

result = blup(y, X, Z, A, σ²_a, σ²_e)
ebv = result.a  # Estimated breeding values
acc = result.accuracy  # Accuracy of EBVs
```

# Reference
Henderson (1984); Mrode (2014); Sorensen & Gianola (2019), Chapter 6
"""
function blup(y::AbstractVector{T}, X::AbstractMatrix{T}, Z::AbstractMatrix{T},
              A::AbstractMatrix{T}, σ²_a::Real, σ²_e::Real) where T<:Real

    n, p = size(X)
    q = size(Z, 2)

    # Validate dimensions
    length(y) == n || throw(DimensionMismatch("y must have $n elements"))
    size(Z, 1) == n || throw(DimensionMismatch("Z must have $n rows"))
    size(A) == (q, q) || throw(DimensionMismatch("A must be $q × $q"))

    # Variance ratio
    λ = σ²_e / σ²_a

    # Build Henderson's Mixed Model Equations (MME)
    # [X'X    X'Z      ] [β]   [X'y]
    # [Z'X    Z'Z + λA⁻¹] [a] = [Z'y]

    A_inv = inv(Symmetric(A))

    XtX = X' * X
    XtZ = X' * Z
    ZtX = Z' * X
    ZtZ = Z' * Z

    C11 = XtX
    C12 = XtZ
    C21 = ZtX
    C22 = ZtZ + λ * A_inv

    rhs1 = X' * y
    rhs2 = Z' * y

    # Full coefficient matrix and RHS
    C = [C11 C12; C21 C22]
    rhs = [rhs1; rhs2]

    # Solve MME
    solution = C \ rhs
    β_hat = solution[1:p]
    a_hat = solution[(p+1):end]

    # Compute inverse of C for standard errors
    C_inv = inv(Symmetric(C))

    # Standard errors of fixed effects
    var_β = σ²_e * C_inv[1:p, 1:p]
    se_β = sqrt.(diag(var_β))

    # Prediction Error Variance (PEV) for random effects
    # PEV(â) = Var(â - a) = C²²_inv * σ²_e
    C22_inv = C_inv[(p+1):end, (p+1):end]
    pev = σ²_e * diag(C22_inv)
    se_a = sqrt.(pev)

    # Accuracy: r = √(1 - PEV/(σ²_a * Aᵢᵢ))
    # For individual i: accuracy² = 1 - PEV_i / Var(a_i) = 1 - PEV_i / (σ²_a * A_ii)
    A_diag = diag(A)
    accuracy = sqrt.(max.(0, 1 .- pev ./ (σ²_a .* A_diag)))

    # Reliability = accuracy²
    reliability = accuracy.^2

    return (
        β = β_hat,
        a = a_hat,
        se_β = se_β,
        se_a = se_a,
        accuracy = accuracy,
        reliability = reliability,
        pev = pev
    )
end

"""
    blue(y::AbstractVector, X::AbstractMatrix, Z::AbstractMatrix,
         V::AbstractMatrix) -> NamedTuple

Compute BLUE (Best Linear Unbiased Estimate) of fixed effects.

# Model
    y = Xβ + ε, ε ~ N(0, V)

BLUE: β̂ = (X'V⁻¹X)⁻¹X'V⁻¹y

# Arguments
- `y`: Response vector
- `X`: Design matrix
- `Z`: Random effects design matrix (for computing V)
- `V`: Variance-covariance matrix of y

# Returns
Named tuple with:
- `β`: BLUE of fixed effects
- `se`: Standard errors
- `vcov`: Variance-covariance matrix of β̂
"""
function blue(y::AbstractVector{T}, X::AbstractMatrix{T},
              V::AbstractMatrix{T}) where T<:Real

    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("y must have $n elements"))
    size(V) == (n, n) || throw(DimensionMismatch("V must be $n × $n"))

    V_inv = inv(Symmetric(V))

    XtVinv = X' * V_inv
    XtVinvX = XtVinv * X

    β_hat = XtVinvX \ (XtVinv * y)

    vcov = inv(Symmetric(XtVinvX))
    se = sqrt.(diag(vcov))

    return (β = β_hat, se = se, vcov = vcov)
end

# =============================================================================
# Animal Model BLUP
# =============================================================================

"""
    animal_model_blup(y::AbstractVector, X::AbstractMatrix,
                      A::AbstractMatrix, σ²_a::Real, σ²_e::Real;
                      groups::Union{Nothing, AbstractVector}=nothing) -> NamedTuple

BLUP for the classical animal model.

# Model
    y = Xβ + a + ε
    a ~ N(0, Aσ²_a)
    ε ~ N(0, Iσ²_e)

Each individual has one random effect (breeding value).

# Arguments
- `y`: Phenotypes (n × 1)
- `X`: Fixed effects design (n × p)
- `A`: Numerator relationship matrix (n × n)
- `σ²_a`: Additive genetic variance
- `σ²_e`: Residual variance
- `groups`: Optional group identifiers for stratified analysis

# Returns
Same as `blup()` but optimized for Z = I case

# Example
```julia
# Simple animal model
X = ones(100, 1)  # Grand mean only
A = compute_A_matrix(pedigree)
result = animal_model_blup(y, X, A, 0.3 * var(y), 0.7 * var(y))
ebv = result.a
```
"""
function animal_model_blup(y::AbstractVector{T}, X::AbstractMatrix{T},
                           A::AbstractMatrix{T}, σ²_a::Real, σ²_e::Real;
                           groups::Union{Nothing, AbstractVector}=nothing) where T<:Real
    n = length(y)
    Z = Matrix{T}(I, n, n)
    return blup(y, X, Z, A, σ²_a, σ²_e)
end

"""
    sire_model_blup(y::AbstractVector, X::AbstractMatrix, sires::AbstractVector,
                    A_sires::AbstractMatrix, σ²_s::Real, σ²_e::Real) -> NamedTuple

BLUP for the sire model.

# Model
    yᵢⱼ = Xᵢⱼβ + sⱼ + εᵢⱼ
    s ~ N(0, Aσ²_s)

# Note
σ²_s = σ²_a / 4 (sire variance is 1/4 of additive variance)

# Arguments
- `y`: Phenotypes
- `X`: Fixed effects design
- `sires`: Vector of sire IDs (integers 1:q)
- `A_sires`: Relationship matrix for sires (q × q)
- `σ²_s`: Sire variance
- `σ²_e`: Residual variance
"""
function sire_model_blup(y::AbstractVector{T}, X::AbstractMatrix{T},
                         sires::AbstractVector{Int}, A_sires::AbstractMatrix{T},
                         σ²_s::Real, σ²_e::Real) where T<:Real
    n = length(y)
    q = size(A_sires, 1)

    # Build Z matrix (incidence matrix for sires)
    Z = zeros(T, n, q)
    for i in 1:n
        if 1 <= sires[i] <= q
            Z[i, sires[i]] = 1.0
        end
    end

    result = blup(y, X, Z, A_sires, σ²_s, σ²_e)

    # Convert sire effects to EBVs (multiply by 2)
    ebv = 2 * result.a

    return (
        β = result.β,
        sire_effects = result.a,
        ebv = ebv,
        se_β = result.se_β,
        se_sire = result.se_a,
        accuracy = result.accuracy
    )
end

# =============================================================================
# Prediction with BLUP
# =============================================================================

"""
    predict_blup(result::NamedTuple, X_new::AbstractMatrix,
                 Z_new::AbstractMatrix) -> Vector

Generate predictions from BLUP results.

    ŷ = X_new * β + Z_new * a
"""
function predict_blup(result::NamedTuple, X_new::AbstractMatrix{T},
                      Z_new::AbstractMatrix{T}) where T<:Real
    return X_new * result.β + Z_new * result.a
end

"""
    predict_unobserved_blup(a_observed::AbstractVector, A::AbstractMatrix,
                            observed_idx::AbstractVector{Int},
                            unobserved_idx::AbstractVector{Int}) -> Vector

Predict breeding values for unobserved individuals using BLUP.

For individuals without phenotypes, their breeding values can be predicted
from relatives using:
    â_u = A_uo * A_oo⁻¹ * â_o

where:
- â_o: BLUPs for observed individuals
- A_oo: Relationship matrix among observed individuals
- A_uo: Relationships between unobserved and observed

# Arguments
- `a_observed`: BLUP of observed individuals
- `A`: Full relationship matrix
- `observed_idx`: Indices of observed individuals
- `unobserved_idx`: Indices of unobserved individuals

# Returns
Predicted breeding values for unobserved individuals
"""
function predict_unobserved_blup(a_observed::AbstractVector{T},
                                  A::AbstractMatrix{T},
                                  observed_idx::AbstractVector{Int},
                                  unobserved_idx::AbstractVector{Int}) where T<:Real
    A_oo = A[observed_idx, observed_idx]
    A_uo = A[unobserved_idx, observed_idx]

    a_unobserved = A_uo * (A_oo \ a_observed)

    return a_unobserved
end

# =============================================================================
# BLUP Accuracy and Reliability
# =============================================================================

"""
    blup_accuracy(pev::AbstractVector, σ²_a::Real,
                  A_diag::AbstractVector) -> Vector

Compute accuracy of BLUP predictions.

    accuracy_i = √(1 - PEV_i / (σ²_a × A_ii))

# Arguments
- `pev`: Prediction error variances
- `σ²_a`: Additive genetic variance
- `A_diag`: Diagonal elements of relationship matrix

# Returns
Vector of accuracies (correlations between true and predicted BVs)
"""
function blup_accuracy(pev::AbstractVector{T}, σ²_a::Real,
                       A_diag::AbstractVector{T}) where T<:Real
    return sqrt.(max.(0, 1 .- pev ./ (σ²_a .* A_diag)))
end

"""
    expected_response(EBV::AbstractVector, selection_intensity::Real,
                      σ_a::Real) -> Real

Compute expected genetic response to selection.

    R = i × σ_a × r

where:
- i: Selection intensity
- σ_a: Additive genetic SD
- r: Accuracy of selection

# Arguments
- `EBV`: Estimated breeding values
- `selection_intensity`: Selection intensity (i)
- `σ_a`: Additive genetic standard deviation

# Returns
Expected response per generation
"""
function expected_response(EBV::AbstractVector{T}, selection_intensity::Real,
                           σ_a::Real) where T<:Real
    r = cor(EBV, EBV)  # This should be replaced with true accuracy
    return selection_intensity * σ_a * r
end

# =============================================================================
# Multi-trait BLUP
# =============================================================================

"""
    multitrait_blup(Y::AbstractMatrix, X::AbstractMatrix, Z::AbstractMatrix,
                    A::AbstractMatrix, G₀::AbstractMatrix,
                    R₀::AbstractMatrix) -> NamedTuple

Multi-trait BLUP for correlated traits.

# Model
    yᵢ = Xᵢβ + Zᵢaᵢ + εᵢ  for trait i
    a ~ N(0, G₀ ⊗ A)
    ε ~ N(0, R₀ ⊗ I)

# Arguments
- `Y`: Phenotype matrix (n × t), t traits
- `X`: Fixed effects design (n × p)
- `Z`: Random effects design (n × q)
- `A`: Relationship matrix (q × q)
- `G₀`: Genetic covariance matrix (t × t)
- `R₀`: Residual covariance matrix (t × t)

# Returns
Named tuple with BLUPs for each trait
"""
function multitrait_blup(Y::AbstractMatrix{T}, X::AbstractMatrix{T},
                         Z::AbstractMatrix{T}, A::AbstractMatrix{T},
                         G₀::AbstractMatrix{T}, R₀::AbstractMatrix{T}) where T<:Real
    n, t = size(Y)
    p = size(X, 2)
    q = size(Z, 2)

    # Vectorize: vec(Y') = (I_t ⊗ X)β + (I_t ⊗ Z)a + ε
    y_vec = vec(Y')

    # Kronecker structures
    X_full = kron(I(t), X)
    Z_full = kron(I(t), Z)
    G = kron(G₀, A)
    R = kron(R₀, Matrix{T}(I, n, n))

    G_inv = inv(Symmetric(G))
    R_inv = inv(Symmetric(R))

    # MME
    XtRinv = X_full' * R_inv
    ZtRinv = Z_full' * R_inv

    C11 = XtRinv * X_full
    C12 = XtRinv * Z_full
    C21 = ZtRinv * X_full
    C22 = ZtRinv * Z_full + G_inv

    rhs1 = XtRinv * y_vec
    rhs2 = ZtRinv * y_vec

    C = [C11 C12; C21 C22]
    rhs = [rhs1; rhs2]

    solution = C \ rhs
    β_vec = solution[1:(p*t)]
    a_vec = solution[(p*t+1):end]

    # Reshape to matrices (p × t) and (q × t)
    β_mat = reshape(β_vec, p, t)
    a_mat = reshape(a_vec, q, t)

    return (β = β_mat, a = a_mat)
end
