# =============================================================================
# lmm.jl - Linear Mixed Models
# =============================================================================
#
# Linear mixed models (LMMs) extend fixed-effects regression by including
# random effects, which is essential for modeling correlated observations
# due to genetic relationships.
#
# Model: y = Xβ + Zu + ε
# where:
#   β: fixed effects
#   u: random effects ~ N(0, Gσ²_u)
#   ε: residuals ~ N(0, Rσ²_e)
#
# Author: StatisticalLearningGenetics Development Team
# Reference: Henderson (1984); Sorensen & Gianola (2019), Chapter 5
# =============================================================================

using LinearAlgebra
using Statistics

# =============================================================================
# Core LMM Fitting
# =============================================================================

"""
    fit_lmm(y::AbstractVector, X::AbstractMatrix, Z::AbstractMatrix;
            G::Union{Nothing, AbstractMatrix}=nothing,
            R::Union{Nothing, AbstractMatrix}=nothing,
            σ²_u::Union{Nothing, Real}=nothing,
            σ²_e::Union{Nothing, Real}=nothing,
            method::Symbol=:reml,
            max_iter::Int=100,
            tol::Real=1e-6) -> NamedTuple

Fit a linear mixed model.

# Model
    y = Xβ + Zu + ε
    u ~ N(0, Gσ²_u)
    ε ~ N(0, Rσ²_e)

# Arguments
- `y`: Response vector (n × 1)
- `X`: Fixed effects design matrix (n × p)
- `Z`: Random effects design matrix (n × q)
- `G`: Correlation matrix for random effects (default: I)
- `R`: Residual correlation matrix (default: I)
- `σ²_u`: Random effect variance (if known)
- `σ²_e`: Residual variance (if known)
- `method`: Variance estimation method (:reml, :ml, :mme)
- `max_iter`: Maximum iterations for variance estimation
- `tol`: Convergence tolerance

# Returns
Named tuple with:
- `β`: Fixed effects estimates (BLUE)
- `u`: Random effects predictions (BLUP)
- `σ²_u`: Random effect variance estimate
- `σ²_e`: Residual variance estimate
- `fitted`: Fitted values (Xβ + Zu)
- `residuals`: Residuals (y - fitted)
- `loglik`: Log-likelihood at convergence
- `converged`: Convergence status

# Example
```julia
# Simple animal model
# y = μ + animal + ε
n = 100
X = ones(n, 1)  # Just intercept
Z = I(n)        # Each animal is a random effect
A = relationship_matrix  # Numerator relationship matrix

result = fit_lmm(y, X, Z, G=A)
β = result.β    # Population mean
u = result.u    # Breeding values
```

# Reference
Henderson (1984); Sorensen & Gianola (2019), Chapter 5
"""
function fit_lmm(y::AbstractVector{T}, X::AbstractMatrix{T}, Z::AbstractMatrix{T};
                 G::Union{Nothing, AbstractMatrix}=nothing,
                 R::Union{Nothing, AbstractMatrix}=nothing,
                 σ²_u::Union{Nothing, Real}=nothing,
                 σ²_e::Union{Nothing, Real}=nothing,
                 method::Symbol=:reml,
                 max_iter::Int=100,
                 tol::Real=1e-6) where T<:Real

    n, p = size(X)
    q = size(Z, 2)

    length(y) == n || throw(DimensionMismatch("y length must match X rows"))
    size(Z, 1) == n || throw(DimensionMismatch("Z rows must match X rows"))

    # Default G and R
    G_mat = isnothing(G) ? Matrix{T}(I, q, q) : Matrix{T}(G)
    R_mat = isnothing(R) ? Matrix{T}(I, n, n) : Matrix{T}(R)

    # If variances are known, use direct solution
    if !isnothing(σ²_u) && !isnothing(σ²_e)
        return _solve_lmm_known_variance(y, X, Z, G_mat, R_mat, σ²_u, σ²_e)
    end

    # Otherwise estimate variances
    if method == :reml
        return _fit_lmm_reml(y, X, Z, G_mat, R_mat, max_iter, tol)
    elseif method == :ml
        return _fit_lmm_ml(y, X, Z, G_mat, R_mat, max_iter, tol)
    elseif method == :mme
        return _fit_lmm_mme(y, X, Z, G_mat, R_mat, max_iter, tol)
    else
        throw(ArgumentError("method must be :reml, :ml, or :mme"))
    end
end

"""
    _solve_lmm_known_variance(y, X, Z, G, R, σ²_u, σ²_e) -> NamedTuple

Solve LMM with known variance components using Henderson's MME.
"""
function _solve_lmm_known_variance(y::AbstractVector{T}, X::AbstractMatrix{T},
                                    Z::AbstractMatrix{T}, G::AbstractMatrix{T},
                                    R::AbstractMatrix{T}, σ²_u::Real,
                                    σ²_e::Real) where T<:Real
    n, p = size(X)
    q = size(Z, 2)

    # Variance ratio
    λ = σ²_e / σ²_u

    # R inverse
    R_inv = inv(Symmetric(R))

    # G inverse
    G_inv = inv(Symmetric(G))

    # Build Henderson's Mixed Model Equations
    # [X'R⁻¹X    X'R⁻¹Z      ] [β]   [X'R⁻¹y]
    # [Z'R⁻¹X    Z'R⁻¹Z + λG⁻¹] [u] = [Z'R⁻¹y]

    XtRinv = X' * R_inv
    ZtRinv = Z' * R_inv

    C11 = XtRinv * X
    C12 = XtRinv * Z
    C21 = ZtRinv * X
    C22 = ZtRinv * Z + λ * G_inv

    rhs1 = XtRinv * y
    rhs2 = ZtRinv * y

    # Combine into full system
    C = [C11 C12; C21 C22]
    rhs = [rhs1; rhs2]

    # Solve system
    solution = C \ rhs
    β = solution[1:p]
    u = solution[(p+1):end]

    # Fitted values and residuals
    fitted = X * β + Z * u
    residuals = y - fitted

    # Log-likelihood
    V = σ²_e * R + σ²_u * (Z * G * Z')
    loglik = _lmm_loglik(y, X, β, V)

    return (
        β = β,
        u = u,
        σ²_u = σ²_u,
        σ²_e = σ²_e,
        fitted = fitted,
        residuals = residuals,
        loglik = loglik,
        converged = true,
        iterations = 0
    )
end

"""
    _fit_lmm_reml(y, X, Z, G, R, max_iter, tol) -> NamedTuple

Fit LMM using REML estimation for variance components.
"""
function _fit_lmm_reml(y::AbstractVector{T}, X::AbstractMatrix{T},
                        Z::AbstractMatrix{T}, G::AbstractMatrix{T},
                        R::AbstractMatrix{T}, max_iter::Int,
                        tol::Real) where T<:Real
    n, p = size(X)
    q = size(Z, 2)

    # Initial variance estimates
    y_var = var(y)
    σ²_e = 0.5 * y_var
    σ²_u = 0.5 * y_var

    converged = false
    iter = 0

    for outer_iter in 1:max_iter
        iter = outer_iter

        # Current V
        V = σ²_e * R + σ²_u * (Z * G * Z')
        V_inv = inv(Symmetric(V))

        # P matrix for REML
        XtVinv = X' * V_inv
        XtVinvX = XtVinv * X
        XtVinvX_inv = inv(Symmetric(XtVinvX))
        P = V_inv - V_inv * X * XtVinvX_inv * X' * V_inv

        # REML updates (EM-type algorithm)
        # σ²_u_new = (u'G⁻¹u + tr(PZG⁻¹Z')) / q
        # σ²_e_new = (e'R⁻¹e + tr(PR⁻¹)) / n

        # First solve for u and β at current variances
        result = _solve_lmm_known_variance(y, X, Z, G, R, σ²_u, σ²_e)
        β, u = result.β, result.u
        residuals = y - X * β - Z * u

        # Update σ²_e
        R_inv = inv(Symmetric(R))
        σ²_e_new = (residuals' * R_inv * residuals + σ²_e * tr(P * R)) / n

        # Update σ²_u
        G_inv = inv(Symmetric(G))
        ZGZt = Z * G * Z'
        σ²_u_new = (u' * G_inv * u + σ²_u * tr(P * ZGZt)) / q

        # Ensure positive
        σ²_e_new = max(σ²_e_new, 1e-10)
        σ²_u_new = max(σ²_u_new, 1e-10)

        # Check convergence
        if abs(σ²_e_new - σ²_e) < tol * σ²_e &&
           abs(σ²_u_new - σ²_u) < tol * σ²_u
            σ²_e = σ²_e_new
            σ²_u = σ²_u_new
            converged = true
            break
        end

        σ²_e = σ²_e_new
        σ²_u = σ²_u_new
    end

    if !converged
        @warn "REML did not converge in $max_iter iterations"
    end

    # Final solution
    result = _solve_lmm_known_variance(y, X, Z, G, R, σ²_u, σ²_e)

    return (
        β = result.β,
        u = result.u,
        σ²_u = σ²_u,
        σ²_e = σ²_e,
        fitted = result.fitted,
        residuals = result.residuals,
        loglik = result.loglik,
        converged = converged,
        iterations = iter
    )
end

"""
    _fit_lmm_ml(y, X, Z, G, R, max_iter, tol) -> NamedTuple

Fit LMM using Maximum Likelihood estimation.
"""
function _fit_lmm_ml(y::AbstractVector{T}, X::AbstractMatrix{T},
                      Z::AbstractMatrix{T}, G::AbstractMatrix{T},
                      R::AbstractMatrix{T}, max_iter::Int,
                      tol::Real) where T<:Real
    n, p = size(X)
    q = size(Z, 2)

    # Initial estimates
    y_var = var(y)
    σ²_e = 0.5 * y_var
    σ²_u = 0.5 * y_var

    converged = false
    iter = 0

    for outer_iter in 1:max_iter
        iter = outer_iter

        V = σ²_e * R + σ²_u * (Z * G * Z')
        V_inv = inv(Symmetric(V))

        # ML estimate of β
        XtVinv = X' * V_inv
        XtVinvX = XtVinv * X
        β = XtVinvX \ (XtVinv * y)

        residuals = y - X * β

        # ML updates
        σ²_e_new = (residuals' * V_inv * R * V_inv * residuals) / n
        σ²_u_new = (residuals' * V_inv * (Z * G * Z') * V_inv * residuals) / n

        # Ensure positive
        σ²_e_new = max(σ²_e_new, 1e-10)
        σ²_u_new = max(σ²_u_new, 1e-10)

        if abs(σ²_e_new - σ²_e) < tol * σ²_e &&
           abs(σ²_u_new - σ²_u) < tol * σ²_u
            σ²_e = σ²_e_new
            σ²_u = σ²_u_new
            converged = true
            break
        end

        σ²_e = σ²_e_new
        σ²_u = σ²_u_new
    end

    if !converged
        @warn "ML did not converge in $max_iter iterations"
    end

    result = _solve_lmm_known_variance(y, X, Z, G, R, σ²_u, σ²_e)

    return (
        β = result.β,
        u = result.u,
        σ²_u = σ²_u,
        σ²_e = σ²_e,
        fitted = result.fitted,
        residuals = result.residuals,
        loglik = result.loglik,
        converged = converged,
        iterations = iter
    )
end

"""
    _fit_lmm_mme(y, X, Z, G, R, max_iter, tol) -> NamedTuple

Fit LMM using iterative MME with variance estimation.
Simple EM-type algorithm starting from ANOVA variance estimates.
"""
function _fit_lmm_mme(y::AbstractVector{T}, X::AbstractMatrix{T},
                       Z::AbstractMatrix{T}, G::AbstractMatrix{T},
                       R::AbstractMatrix{T}, max_iter::Int,
                       tol::Real) where T<:Real
    n, p = size(X)
    q = size(Z, 2)

    # ANOVA-type initial estimates
    β_ols = X \ y
    e_ols = y - X * β_ols
    sse = sum(e_ols.^2)
    σ²_e = sse / (n - p)

    # Estimate σ²_u from between-group variance
    σ²_u = max(0.1 * var(y), 0.01)

    converged = false
    iter = 0

    for outer_iter in 1:max_iter
        iter = outer_iter

        result = _solve_lmm_known_variance(y, X, Z, G, R, σ²_u, σ²_e)
        β, u = result.β, result.u
        residuals = y - X * β - Z * u

        # Update variance estimates
        σ²_e_new = sum(residuals.^2) / (n - p)

        G_inv = inv(Symmetric(G))
        σ²_u_new = (u' * G_inv * u) / q

        σ²_e_new = max(σ²_e_new, 1e-10)
        σ²_u_new = max(σ²_u_new, 1e-10)

        if abs(σ²_e_new - σ²_e) < tol * σ²_e &&
           abs(σ²_u_new - σ²_u) < tol * σ²_u
            σ²_e = σ²_e_new
            σ²_u = σ²_u_new
            converged = true
            break
        end

        σ²_e = σ²_e_new
        σ²_u = σ²_u_new
    end

    if !converged
        @warn "MME iteration did not converge in $max_iter iterations"
    end

    result = _solve_lmm_known_variance(y, X, Z, G, R, σ²_u, σ²_e)

    return (
        β = result.β,
        u = result.u,
        σ²_u = σ²_u,
        σ²_e = σ²_e,
        fitted = result.fitted,
        residuals = result.residuals,
        loglik = result.loglik,
        converged = converged,
        iterations = iter
    )
end

"""
    _lmm_loglik(y, X, β, V) -> Real

Compute log-likelihood for LMM.
"""
function _lmm_loglik(y::AbstractVector{T}, X::AbstractMatrix{T},
                      β::AbstractVector{T}, V::AbstractMatrix{T}) where T<:Real
    n = length(y)
    residuals = y - X * β
    V_chol = safe_cholesky(Symmetric(V))
    log_det_V = 2 * sum(log.(diag(V_chol.L)))
    quad_form = sum((V_chol.L \ residuals).^2)

    return -0.5 * (n * LOG2PI + log_det_V + quad_form)
end

# =============================================================================
# Convenience Functions
# =============================================================================

"""
    heritability_lmm(result::NamedTuple) -> Real

Compute heritability from fitted LMM.

    h² = σ²_u / (σ²_u + σ²_e)
"""
function heritability_lmm(result::NamedTuple)
    return result.σ²_u / (result.σ²_u + result.σ²_e)
end

"""
    predict_lmm(result::NamedTuple, X_new::AbstractMatrix,
                Z_new::AbstractMatrix) -> Vector

Predict from fitted LMM.

    ŷ = X_new * β + Z_new * u
"""
function predict_lmm(result::NamedTuple, X_new::AbstractMatrix{T},
                     Z_new::AbstractMatrix{T}) where T<:Real
    return X_new * result.β + Z_new * result.u
end
