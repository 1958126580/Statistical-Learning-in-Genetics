# =============================================================================
# gls.jl - Generalized Least Squares regression
# =============================================================================
#
# Generalized Least Squares extends OLS to handle non-spherical errors,
# where Var(ε) = σ²V with V known but not necessarily identity.
#
# This is essential in genetics where observations may be correlated
# due to genetic relationships (family structure, repeated measures).
#
# Author: StatisticalLearningGenetics Development Team
# Reference: Sorensen & Gianola (2019), Chapter 4
# =============================================================================

using LinearAlgebra
using Statistics

# =============================================================================
# Generalized Least Squares
# =============================================================================

"""
    fit(model::GeneralizedLeastSquares, X::AbstractMatrix, y::AbstractVector;
        intercept::Bool=true) -> ModelFit

Fit a generalized least squares model.

# Model
    y = Xβ + ε
    ε ~ N(0, σ²V)

where V is a known correlation/covariance structure.

# Estimation
GLS estimator: β̂_GLS = (X'V⁻¹X)⁻¹X'V⁻¹y

This is the Best Linear Unbiased Estimator (BLUE) when V is known.

# Arguments
- `model`: GeneralizedLeastSquares with correlation matrix V
- `X`: Design matrix (n × p)
- `y`: Response vector (n × 1)
- `intercept`: If true, add intercept column (default: true)

# Returns
ModelFit object with GLS estimates

# Example
```julia
# Correlated errors with AR(1) structure
n = 100
ρ = 0.5
V = [ρ^abs(i-j) for i in 1:n, j in 1:n]

model = GeneralizedLeastSquares(V)
fit_result = fit(model, X, y)
```

# Reference
Sorensen & Gianola (2019), Section 4.3
"""
function fit(model::GeneralizedLeastSquares, X::AbstractMatrix{T},
             y::AbstractVector{T}; intercept::Bool=true) where T<:Real

    n = length(y)
    V = model.V

    # Validate dimensions
    size(V) == (n, n) || throw(DimensionMismatch(
        "V must be $n × $n, got $(size(V))"
    ))

    # Add intercept if requested
    if intercept
        X_full = hcat(ones(T, n), X)
    else
        X_full = X
    end

    n_X, p = size(X_full)
    n == n_X || throw(DimensionMismatch(
        "y has length $n but X has $n_X rows"
    ))

    # Compute V⁻¹ using Cholesky decomposition
    V_chol = safe_cholesky(Symmetric(V))
    V_inv = inv(V_chol)

    # GLS normal equations: (X'V⁻¹X)β = X'V⁻¹y
    XtVinv = X_full' * V_inv
    XtVinvX = XtVinv * X_full
    XtVinvy = XtVinv * y

    # Solve for β
    β_hat = XtVinvX \ XtVinvy

    # Fitted values and residuals
    fitted_values = X_full * β_hat
    residuals = y - fitted_values

    # Residual variance estimate
    # σ̂² = e'V⁻¹e / (n - p)
    df_residual = n - p
    weighted_ss = residuals' * (V_inv * residuals)
    σ²_hat = weighted_ss / df_residual

    # Variance-covariance matrix of β̂
    # Var(β̂) = σ²(X'V⁻¹X)⁻¹
    vcov_β = σ²_hat * inv(Symmetric(XtVinvX))

    # Log-likelihood
    # L = -n/2 log(2π) - 1/2 log|σ²V| - 1/2 e'(σ²V)⁻¹e
    log_det_V = logdet(V_chol)
    loglik = -n/2 * log(2π) - n/2 * log(σ²_hat) - 0.5 * log_det_V - weighted_ss / (2 * σ²_hat)

    return ModelFit(
        model,
        β_hat,
        residuals,
        fitted_values,
        vcov_β,
        σ²_hat,
        loglik,
        n,
        p,
        converged=true,
        iterations=0
    )
end

# =============================================================================
# Weighted Least Squares
# =============================================================================

"""
    fit(model::WeightedLeastSquares, X::AbstractMatrix, y::AbstractVector;
        intercept::Bool=true) -> ModelFit

Fit a weighted least squares model.

# Model
    y = Xβ + ε
    Var(εᵢ) = σ²/wᵢ

WLS is a special case of GLS where V = diag(1/w₁, ..., 1/wₙ).

# Estimation
WLS estimator: β̂_WLS = (X'WX)⁻¹X'Wy where W = diag(w)

# Arguments
- `model`: WeightedLeastSquares with weight vector
- `X`: Design matrix (n × p)
- `y`: Response vector (n × 1)
- `intercept`: If true, add intercept column (default: true)

# Example
```julia
# Weights inversely proportional to variance
weights = 1 ./ variances
model = WeightedLeastSquares(weights)
fit_result = fit(model, X, y)
```

# Applications in Genetics
- Meta-analysis (weight by inverse variance)
- Heteroscedastic phenotypes (different residual variances)
- Repeated measures with different precision
"""
function fit(model::WeightedLeastSquares, X::AbstractMatrix{T},
             y::AbstractVector{T}; intercept::Bool=true) where T<:Real

    n = length(y)
    w = model.weights

    length(w) == n || throw(DimensionMismatch(
        "Weight vector must have length $n"
    ))
    all(w .> 0) || throw(ArgumentError("All weights must be positive"))

    # Add intercept if requested
    if intercept
        X_full = hcat(ones(T, n), X)
    else
        X_full = X
    end

    p = size(X_full, 2)

    # Weighted normal equations
    W = Diagonal(w)
    sqrtW = Diagonal(sqrt.(w))

    # Transform to standard OLS: √W y = √W X β + √W ε
    X_w = sqrtW * X_full
    y_w = sqrtW * y

    # Solve weighted least squares
    XtWX = X_full' * W * X_full
    XtWy = X_full' * W * y

    β_hat = XtWX \ XtWy

    # Fitted values and residuals
    fitted_values = X_full * β_hat
    residuals = y - fitted_values

    # Weighted residual sum of squares
    df_residual = n - p
    weighted_ss = sum(w .* residuals.^2)
    σ²_hat = weighted_ss / df_residual

    # Variance-covariance matrix
    vcov_β = σ²_hat * inv(Symmetric(XtWX))

    # Log-likelihood
    loglik = -n/2 * log(2π) - n/2 * log(σ²_hat) + 0.5 * sum(log.(w)) -
             weighted_ss / (2 * σ²_hat)

    return ModelFit(
        model,
        β_hat,
        residuals,
        fitted_values,
        vcov_β,
        σ²_hat,
        loglik,
        n,
        p,
        converged=true,
        iterations=0
    )
end

# =============================================================================
# Feasible GLS (FGLS)
# =============================================================================

"""
    feasible_gls(X::AbstractMatrix, y::AbstractVector;
                 estimate_V::Function=ar1_covariance,
                 max_iter::Int=10, tol::Real=1e-6,
                 intercept::Bool=true) -> ModelFit

Fit a Feasible GLS model where V is estimated from residuals.

When V is unknown, FGLS proceeds iteratively:
1. Fit OLS to get initial residuals
2. Estimate V from residuals
3. Fit GLS using estimated V
4. Repeat until convergence

# Arguments
- `X`: Design matrix
- `y`: Response vector
- `estimate_V`: Function that estimates V from residuals
- `max_iter`: Maximum iterations
- `tol`: Convergence tolerance
- `intercept`: If true, add intercept column

# Returns
ModelFit with FGLS estimates

# Note
FGLS is consistent but generally not efficient in finite samples.
Bootstrap standard errors are recommended.
"""
function feasible_gls(X::AbstractMatrix{T}, y::AbstractVector{T};
                      estimate_V::Function=ar1_covariance,
                      max_iter::Int=10, tol::Real=1e-6,
                      intercept::Bool=true) where T<:Real

    n = length(y)

    # Step 1: Initial OLS
    fit_ols = fit(OrdinaryLeastSquares, X, y, intercept=intercept)
    β_current = fit_ols.coefficients
    residuals = fit_ols.residuals

    # Iterate
    for iter in 1:max_iter
        # Step 2: Estimate V from residuals
        V_hat = estimate_V(residuals)

        # Step 3: Fit GLS
        model_gls = GeneralizedLeastSquares(V_hat)
        fit_gls = fit(model_gls, X, y, intercept=intercept)
        β_new = fit_gls.coefficients

        # Check convergence
        if maximum(abs.(β_new - β_current)) < tol
            return ModelFit(
                model_gls,
                β_new,
                fit_gls.residuals,
                fit_gls.fitted_values,
                fit_gls.vcov,
                fit_gls.sigma2,
                fit_gls.loglik,
                fit_gls.n,
                fit_gls.p,
                converged=true,
                iterations=iter
            )
        end

        β_current = β_new
        residuals = fit_gls.residuals
    end

    @warn "FGLS did not converge in $max_iter iterations"

    # Return last fit
    V_hat = estimate_V(residuals)
    model_gls = GeneralizedLeastSquares(V_hat)
    fit_gls = fit(model_gls, X, y, intercept=intercept)

    return ModelFit(
        model_gls,
        fit_gls.coefficients,
        fit_gls.residuals,
        fit_gls.fitted_values,
        fit_gls.vcov,
        fit_gls.sigma2,
        fit_gls.loglik,
        fit_gls.n,
        fit_gls.p,
        converged=false,
        iterations=max_iter
    )
end

"""
    ar1_covariance(residuals::AbstractVector) -> Matrix

Estimate AR(1) covariance structure from residuals.

Assumes Corr(εᵢ, εⱼ) = ρ^|i-j| where ρ is estimated from residuals.
"""
function ar1_covariance(residuals::AbstractVector{T}) where T<:Real
    n = length(residuals)

    # Estimate ρ from autocorrelation
    e_lag = residuals[1:end-1]
    e_current = residuals[2:end]
    ρ = cor(e_lag, e_current)

    # Bound ρ to ensure positive definiteness
    ρ = clamp(ρ, -0.999, 0.999)

    # Construct correlation matrix
    V = Matrix{T}(undef, n, n)
    for i in 1:n
        for j in 1:n
            V[i, j] = ρ^abs(i - j)
        end
    end

    return V
end

"""
    compound_symmetry_covariance(residuals::AbstractVector;
                                  group::AbstractVector{Int}) -> Matrix

Estimate compound symmetry covariance for grouped data.

Within groups: Corr(εᵢ, εⱼ) = ρ
Between groups: Corr(εᵢ, εⱼ) = 0
"""
function compound_symmetry_covariance(residuals::AbstractVector{T};
                                       group::AbstractVector{Int}) where T<:Real
    n = length(residuals)
    length(group) == n || throw(DimensionMismatch("group must have same length as residuals"))

    # Estimate within-group correlation
    unique_groups = unique(group)
    n_groups = length(unique_groups)

    total_correlation = 0.0
    n_pairs = 0

    for g in unique_groups
        idx = findall(==(g), group)
        ng = length(idx)
        if ng > 1
            group_resid = residuals[idx]
            for i in 1:ng
                for j in (i+1):ng
                    total_correlation += group_resid[i] * group_resid[j]
                    n_pairs += 1
                end
            end
        end
    end

    ρ = n_pairs > 0 ? total_correlation / (n_pairs * var(residuals)) : 0.0
    ρ = clamp(ρ, -0.999, 0.999)

    # Construct correlation matrix
    V = Matrix{T}(I, n, n)
    for i in 1:n
        for j in (i+1):n
            if group[i] == group[j]
                V[i, j] = ρ
                V[j, i] = ρ
            end
        end
    end

    return V
end

# =============================================================================
# Prediction for GLS
# =============================================================================

"""
    predict(fit::ModelFit{GeneralizedLeastSquares}, X_new::AbstractMatrix;
            intercept::Bool=true) -> Vector

Generate predictions from a fitted GLS model.

Note: For prediction, we use the same formula as OLS: ŷ = X_new β̂
The GLS affects parameter estimation but not prediction formula.
"""
function predict(fit::ModelFit{GeneralizedLeastSquares, T},
                 X_new::AbstractMatrix{T}; intercept::Bool=true) where T<:Real
    if intercept
        X_full = hcat(ones(T, size(X_new, 1)), X_new)
    else
        X_full = X_new
    end

    return X_full * fit.coefficients
end

"""
    predict(fit::ModelFit{WeightedLeastSquares}, X_new::AbstractMatrix;
            intercept::Bool=true) -> Vector

Generate predictions from a fitted WLS model.
"""
function predict(fit::ModelFit{WeightedLeastSquares, T},
                 X_new::AbstractMatrix{T}; intercept::Bool=true) where T<:Real
    if intercept
        X_full = hcat(ones(T, size(X_new, 1)), X_new)
    else
        X_full = X_new
    end

    return X_full * fit.coefficients
end
