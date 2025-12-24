# =============================================================================
# ridge.jl - Ridge Regression (L2 penalized regression)
# =============================================================================
#
# Ridge regression adds an L2 penalty to OLS, shrinking coefficients toward zero.
# This is fundamental in genomics where p >> n (more predictors than samples).
#
# The ridge estimator: β̂_ridge = argmin {||y - Xβ||² + λ||β||²}
#                                = (X'X + λI)⁻¹X'y
#
# Author: StatisticalLearningGenetics Development Team
# Reference: Sorensen & Gianola (2019), Chapter 9
# =============================================================================

using LinearAlgebra
using Statistics
using Optim

# =============================================================================
# Ridge Regression Core
# =============================================================================

"""
    fit(model::RidgeRegression, X::AbstractMatrix, y::AbstractVector;
        intercept::Bool=true, standardize::Bool=true) -> ModelFit

Fit a ridge regression model.

# Model
    β̂_ridge = argmin {∑(yᵢ - xᵢ'β)² + λ∑βⱼ²}

# Properties
- Shrinks coefficients toward zero
- Never exactly zero (unlike LASSO)
- Handles multicollinearity
- Equivalent to Bayesian regression with β ~ N(0, σ²/λ I)

# Arguments
- `model`: RidgeRegression with penalty λ
- `X`: Design matrix (n × p)
- `y`: Response vector (n × 1)
- `intercept`: If true, add unpenalized intercept (default: true)
- `standardize`: If true, standardize X before fitting (default: true)

# Returns
ModelFit object with ridge estimates

# Example
```julia
# Choose penalty via cross-validation
λ_cv = ridge_cv(X, y)
model = RidgeRegression(λ_cv)
fit_result = fit(model, X, y)
```

# Reference
Hoerl & Kennard (1970); Sorensen & Gianola (2019), Chapter 9
"""
function fit(model::RidgeRegression, X::AbstractMatrix{T},
             y::AbstractVector{T}; intercept::Bool=true,
             standardize::Bool=true) where T<:Real

    n = length(y)
    p_orig = size(X, 2)
    λ = model.λ

    # Center y
    ȳ = mean(y)
    y_centered = y .- ȳ

    # Standardize X if requested
    if standardize
        X_means = vec(mean(X, dims=1))
        X_sds = vec(std(X, dims=1))
        # Handle zero variance columns
        X_sds[X_sds .== 0] .= 1.0
        X_std = (X .- X_means') ./ X_sds'
    else
        X_means = zeros(T, p_orig)
        X_sds = ones(T, p_orig)
        X_std = X
    end

    # Ridge solution (without intercept in penalty)
    XtX = X_std' * X_std
    Xty = X_std' * y_centered

    # (X'X + λI)⁻¹X'y
    β_std = (XtX + λ * I(p_orig)) \ Xty

    # Transform back to original scale
    β_orig = β_std ./ X_sds

    # Compute intercept
    β0 = ȳ - sum(X_means .* β_orig)

    # Full coefficient vector
    if intercept
        β_hat = vcat(β0, β_orig)
        X_full = hcat(ones(T, n), X)
        p = p_orig + 1
    else
        β_hat = β_orig
        X_full = X
        p = p_orig
    end

    # Fitted values and residuals
    fitted_values = X_full * β_hat
    residuals = y - fitted_values

    # Degrees of freedom for ridge
    # df(λ) = tr(X(X'X + λI)⁻¹X') = ∑ dⱼ²/(dⱼ² + λ)
    # where dⱼ are singular values of X
    svd_X = svd(X_std)
    d = svd_X.S
    df_model = sum(d.^2 ./ (d.^2 .+ λ))
    if intercept
        df_model += 1  # Add 1 for intercept
    end
    df_residual = n - df_model

    # Residual variance
    σ²_hat = sum(residuals.^2) / df_residual

    # Approximate variance-covariance (using ridge formula)
    # This is an approximation; Bayesian approach gives better intervals
    ridge_inv = (XtX + λ * I(p_orig)) \ XtX * ((XtX + λ * I(p_orig)) \ I(p_orig))

    if standardize
        # Transform covariance to original scale
        D_inv = Diagonal(1 ./ X_sds)
        vcov_β_orig = σ²_hat * D_inv * ridge_inv * D_inv
    else
        vcov_β_orig = σ²_hat * ridge_inv
    end

    if intercept
        # Add intercept variance (simplified)
        vcov_β = zeros(T, p, p)
        vcov_β[1, 1] = σ²_hat / n  # Approximate
        vcov_β[2:end, 2:end] = vcov_β_orig
    else
        vcov_β = vcov_β_orig
    end

    # Log-likelihood (approximate, using ridge estimates)
    loglik = -n/2 * log(2π) - n/2 * log(σ²_hat) - sum(residuals.^2) / (2 * σ²_hat)

    return ModelFit(
        model,
        β_hat,
        residuals,
        fitted_values,
        vcov_β,
        σ²_hat,
        loglik,
        n,
        Int(ceil(df_model)),  # Round effective parameters
        converged=true,
        iterations=0
    )
end

# =============================================================================
# Cross-Validation for λ Selection
# =============================================================================

"""
    ridge_cv(X::AbstractMatrix, y::AbstractVector;
             λ_grid::Union{Nothing, AbstractVector}=nothing,
             nfolds::Int=10, intercept::Bool=true,
             standardize::Bool=true) -> NamedTuple

Select ridge penalty λ via k-fold cross-validation.

# Arguments
- `X`: Design matrix
- `y`: Response vector
- `λ_grid`: Grid of λ values to try (default: automatic)
- `nfolds`: Number of CV folds (default: 10)
- `intercept`: Add intercept (default: true)
- `standardize`: Standardize X (default: true)

# Returns
Named tuple with:
- `λ_min`: λ with minimum CV error
- `λ_1se`: Largest λ within 1 SE of minimum (more regularization)
- `cv_errors`: CV errors for each λ
- `cv_se`: Standard errors of CV errors
- `λ_grid`: Grid of λ values tested

# Example
```julia
cv_result = ridge_cv(X, y)
λ_opt = cv_result.λ_min
# or more regularized choice:
λ_opt = cv_result.λ_1se
```
"""
function ridge_cv(X::AbstractMatrix{T}, y::AbstractVector{T};
                  λ_grid::Union{Nothing, AbstractVector}=nothing,
                  nfolds::Int=10, intercept::Bool=true,
                  standardize::Bool=true) where T<:Real

    n = length(y)
    p = size(X, 2)

    # Default λ grid
    if isnothing(λ_grid)
        # Range from small to large penalty
        λ_max = maximum(abs.(X' * y)) / n
        λ_min = λ_max * 1e-4
        λ_grid = 10.0 .^ range(log10(λ_min), log10(λ_max), length=100)
    end

    n_λ = length(λ_grid)

    # Create fold assignments
    fold_ids = mod.(randperm(n), nfolds) .+ 1

    # Storage for CV errors
    cv_mse = zeros(T, nfolds, n_λ)

    for fold in 1:nfolds
        # Split data
        test_idx = findall(==(fold), fold_ids)
        train_idx = findall(!=(fold), fold_ids)

        X_train, X_test = X[train_idx, :], X[test_idx, :]
        y_train, y_test = y[train_idx], y[test_idx]

        for (j, λ) in enumerate(λ_grid)
            model = RidgeRegression(λ)
            fit_result = fit(model, X_train, y_train,
                           intercept=intercept, standardize=standardize)

            # Predict on test set
            y_pred = predict(fit_result, X_test, intercept=intercept)

            # MSE for this fold
            cv_mse[fold, j] = mean((y_test - y_pred).^2)
        end
    end

    # Average CV errors and standard errors
    cv_errors = vec(mean(cv_mse, dims=1))
    cv_se = vec(std(cv_mse, dims=1)) / sqrt(nfolds)

    # Find λ_min (minimum CV error)
    idx_min = argmin(cv_errors)
    λ_min = λ_grid[idx_min]

    # Find λ_1se (largest λ within 1 SE of minimum)
    threshold = cv_errors[idx_min] + cv_se[idx_min]
    λ_1se_idx = findlast(cv_errors .<= threshold)
    λ_1se = λ_grid[λ_1se_idx]

    return (
        λ_min = λ_min,
        λ_1se = λ_1se,
        cv_errors = cv_errors,
        cv_se = cv_se,
        λ_grid = λ_grid
    )
end

"""
    generalized_cv(X::AbstractMatrix, y::AbstractVector, λ::Real;
                   intercept::Bool=true) -> Real

Compute Generalized Cross-Validation (GCV) score for ridge regression.

GCV(λ) = n⁻¹||y - ŷ||² / (1 - df(λ)/n)²

GCV provides a computationally efficient approximation to leave-one-out CV.

# Arguments
- `X`: Design matrix
- `y`: Response vector
- `λ`: Penalty parameter
- `intercept`: Add intercept (default: true)

# Returns
GCV score (lower is better)
"""
function generalized_cv(X::AbstractMatrix{T}, y::AbstractVector{T}, λ::Real;
                        intercept::Bool=true) where T<:Real
    n = length(y)

    if intercept
        y_centered = y .- mean(y)
    else
        y_centered = y
    end

    # SVD of X
    svd_X = svd(X)
    d = svd_X.S

    # Effective degrees of freedom
    df = sum(d.^2 ./ (d.^2 .+ λ))
    if intercept
        df += 1
    end

    # Fit model and get residuals
    model = RidgeRegression(λ)
    fit_result = fit(model, X, y, intercept=intercept)
    rss = sum(fit_result.residuals.^2)

    # GCV score
    gcv = (rss / n) / (1 - df/n)^2

    return gcv
end

"""
    ridge_gcv(X::AbstractMatrix, y::AbstractVector;
              λ_grid::Union{Nothing, AbstractVector}=nothing,
              intercept::Bool=true) -> NamedTuple

Select ridge penalty λ via Generalized Cross-Validation.

Faster than k-fold CV but less reliable for small samples.
"""
function ridge_gcv(X::AbstractMatrix{T}, y::AbstractVector{T};
                   λ_grid::Union{Nothing, AbstractVector}=nothing,
                   intercept::Bool=true) where T<:Real

    n, p = size(X)

    # Default λ grid
    if isnothing(λ_grid)
        λ_max = maximum(abs.(X' * y)) / n
        λ_min = λ_max * 1e-4
        λ_grid = 10.0 .^ range(log10(λ_min), log10(λ_max), length=100)
    end

    # Compute GCV for each λ
    gcv_scores = [generalized_cv(X, y, λ, intercept=intercept) for λ in λ_grid]

    # Find optimal λ
    idx_min = argmin(gcv_scores)
    λ_opt = λ_grid[idx_min]

    return (
        λ_opt = λ_opt,
        gcv_scores = gcv_scores,
        λ_grid = λ_grid
    )
end

# =============================================================================
# Prediction
# =============================================================================

"""
    predict(fit::ModelFit{RidgeRegression}, X_new::AbstractMatrix;
            intercept::Bool=true) -> Vector

Generate predictions from a fitted ridge regression model.
"""
function predict(fit::ModelFit{RidgeRegression, T},
                 X_new::AbstractMatrix{T}; intercept::Bool=true) where T<:Real
    if intercept
        X_full = hcat(ones(T, size(X_new, 1)), X_new)
    else
        X_full = X_new
    end

    return X_full * fit.coefficients
end

# =============================================================================
# Regularization Path
# =============================================================================

"""
    ridge_path(X::AbstractMatrix, y::AbstractVector;
               λ_grid::Union{Nothing, AbstractVector}=nothing,
               intercept::Bool=true, standardize::Bool=true) -> NamedTuple

Compute the full ridge regularization path.

# Returns
Named tuple with:
- `λ_grid`: Penalty values
- `coefficients`: Matrix of coefficients (p × n_λ)
- `df`: Effective degrees of freedom for each λ

# Visualization
Plot coefficients vs log(λ) to see shrinkage path.
"""
function ridge_path(X::AbstractMatrix{T}, y::AbstractVector{T};
                    λ_grid::Union{Nothing, AbstractVector}=nothing,
                    intercept::Bool=true, standardize::Bool=true) where T<:Real

    n, p = size(X)

    # Default λ grid
    if isnothing(λ_grid)
        λ_max = maximum(abs.(X' * y)) / n
        λ_min = λ_max * 1e-6
        λ_grid = 10.0 .^ range(log10(λ_min), log10(λ_max), length=100)
    end

    n_λ = length(λ_grid)
    p_full = intercept ? p + 1 : p

    # Storage
    coefficients = Matrix{T}(undef, p_full, n_λ)
    df_path = Vector{T}(undef, n_λ)

    # Compute coefficients for each λ
    for (j, λ) in enumerate(λ_grid)
        model = RidgeRegression(λ)
        fit_result = fit(model, X, y, intercept=intercept, standardize=standardize)
        coefficients[:, j] = fit_result.coefficients

        # Effective df
        svd_X = svd(X)
        d = svd_X.S
        df_path[j] = sum(d.^2 ./ (d.^2 .+ λ))
        if intercept
            df_path[j] += 1
        end
    end

    return (
        λ_grid = λ_grid,
        coefficients = coefficients,
        df = df_path
    )
end

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, fit::ModelFit{RidgeRegression})
    println(io, "Ridge Regression")
    println(io, "="^40)
    @printf(io, "Penalty λ: %.4f\n", fit.model.λ)
    println(io, "Number of observations: $(fit.n)")
    println(io, "Effective parameters: $(fit.p)")
    println(io, "")
    println(io, "Coefficients (first 10 shown):")
    n_show = min(10, length(fit.coefficients))
    for j in 1:n_show
        @printf(io, "  β_%d = %8.4f\n", j, fit.coefficients[j])
    end
    if length(fit.coefficients) > 10
        println(io, "  ...")
    end
    println(io, "")
    @printf(io, "Residual standard error: %.4f\n", sqrt(fit.sigma2))
end
