# =============================================================================
# lasso.jl - LASSO and Elastic Net regression
# =============================================================================
#
# The LASSO (Least Absolute Shrinkage and Selection Operator) performs both
# regularization and variable selection by using an L1 penalty.
#
# LASSO: β̂ = argmin {||y - Xβ||² + λ||β||₁}
#
# Unlike ridge regression, LASSO can produce exactly zero coefficients,
# making it suitable for sparse genomic models.
#
# Author: StatisticalLearningGenetics Development Team
# Reference: Tibshirani (1996); Sorensen & Gianola (2019), Chapter 9
# =============================================================================

using LinearAlgebra
using Statistics

# =============================================================================
# LASSO via Coordinate Descent
# =============================================================================

"""
    fit(model::LassoRegression, X::AbstractMatrix, y::AbstractVector;
        intercept::Bool=true, standardize::Bool=true,
        max_iter::Int=1000, tol::Real=1e-7) -> ModelFit

Fit a LASSO regression model using coordinate descent.

# Model
    β̂_lasso = argmin {∑(yᵢ - xᵢ'β)² + λ∑|βⱼ|}

# Properties
- Produces sparse solutions (many βⱼ = 0)
- Performs variable selection
- Can select at most min(n, p) variables
- Equivalent to Bayesian regression with Laplace prior

# Arguments
- `model`: LassoRegression with penalty λ
- `X`: Design matrix (n × p)
- `y`: Response vector (n × 1)
- `intercept`: If true, add unpenalized intercept (default: true)
- `standardize`: If true, standardize X before fitting (default: true)
- `max_iter`: Maximum coordinate descent iterations (default: 1000)
- `tol`: Convergence tolerance (default: 1e-7)

# Algorithm
Coordinate descent with soft-thresholding:
    βⱼ ← S(∑ᵢxᵢⱼrᵢ, λ) / ∑ᵢxᵢⱼ²

where S(z, λ) = sign(z)max(|z| - λ, 0) is the soft-thresholding operator.

# Example
```julia
# Choose penalty via cross-validation
λ_cv = lasso_cv(X, y).λ_min
model = LassoRegression(λ_cv)
fit_result = fit(model, X, y)

# Get selected variables
selected = findall(abs.(fit_result.coefficients) .> 0)
```

# Reference
Friedman et al. (2010), Regularization Paths for GLMs via Coordinate Descent
"""
function fit(model::LassoRegression, X::AbstractMatrix{T},
             y::AbstractVector{T}; intercept::Bool=true,
             standardize::Bool=true, max_iter::Int=1000,
             tol::Real=1e-7) where T<:Real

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
        X_sds[X_sds .== 0] .= 1.0
        X_std = (X .- X_means') ./ X_sds'
    else
        X_means = zeros(T, p_orig)
        X_sds = ones(T, p_orig)
        X_std = X
    end

    # Pre-compute X'X diagonal (for coordinate descent)
    X_col_norms_sq = vec(sum(X_std.^2, dims=1))

    # Initialize
    β = zeros(T, p_orig)
    residuals = copy(y_centered)

    # Coordinate descent
    converged = false
    iter = 0

    for outer_iter in 1:max_iter
        iter = outer_iter
        β_old = copy(β)

        # Cycle through coordinates
        for j in 1:p_orig
            if X_col_norms_sq[j] == 0
                continue
            end

            # Add back current coefficient's contribution to residuals
            residuals .+= X_std[:, j] .* β[j]

            # Compute soft-thresholding update
            ρ_j = X_std[:, j]' * residuals
            β[j] = soft_threshold(ρ_j, n * λ) / X_col_norms_sq[j]

            # Update residuals
            residuals .-= X_std[:, j] .* β[j]
        end

        # Check convergence
        if maximum(abs.(β - β_old)) < tol
            converged = true
            break
        end
    end

    if !converged
        @warn "LASSO did not converge in $max_iter iterations"
    end

    # Transform back to original scale
    β_orig = β ./ X_sds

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
    final_residuals = y - fitted_values

    # Count non-zero coefficients (excluding intercept)
    n_nonzero = sum(abs.(β_orig) .> 0)
    df_model = n_nonzero + (intercept ? 1 : 0)
    df_residual = n - df_model

    # Residual variance
    σ²_hat = df_residual > 0 ? sum(final_residuals.^2) / df_residual : sum(final_residuals.^2) / n

    # Approximate variance-covariance (for non-zero coefficients only)
    # This is a rough approximation; use bootstrap for reliable inference
    active = abs.(β_hat) .> 0
    if any(active)
        X_active = X_full[:, active]
        vcov_active = σ²_hat * inv(X_active' * X_active)
        vcov_β = zeros(T, p, p)
        vcov_β[active, active] = vcov_active
    else
        vcov_β = zeros(T, p, p)
    end

    # Log-likelihood
    loglik = -n/2 * log(2π) - n/2 * log(σ²_hat) - sum(final_residuals.^2) / (2 * σ²_hat)

    return ModelFit(
        model,
        β_hat,
        final_residuals,
        fitted_values,
        vcov_β,
        σ²_hat,
        loglik,
        n,
        df_model,
        converged=converged,
        iterations=iter
    )
end

"""
    soft_threshold(z::Real, λ::Real) -> Real

Soft-thresholding operator (proximal operator for L1 norm).

    S(z, λ) = sign(z) × max(|z| - λ, 0)

This shrinks z toward zero by λ, setting it to exactly zero if |z| ≤ λ.
"""
function soft_threshold(z::Real, λ::Real)
    if z > λ
        return z - λ
    elseif z < -λ
        return z + λ
    else
        return 0.0
    end
end

# =============================================================================
# Elastic Net
# =============================================================================

"""
    fit(model::ElasticNet, X::AbstractMatrix, y::AbstractVector;
        intercept::Bool=true, standardize::Bool=true,
        max_iter::Int=1000, tol::Real=1e-7) -> ModelFit

Fit an Elastic Net regression model.

# Model
    β̂ = argmin {||y - Xβ||² + λ(α||β||₁ + (1-α)||β||²/2)}

# Properties
- Combines L1 and L2 penalties
- α = 1: Pure LASSO
- α = 0: Pure Ridge
- Can select more than n variables (unlike LASSO)
- Handles correlated predictors better than LASSO (grouping effect)

# Arguments
- `model`: ElasticNet with penalty λ and mixing α
- `X`: Design matrix
- `y`: Response vector
- `intercept`: Add unpenalized intercept (default: true)
- `standardize`: Standardize X (default: true)
- `max_iter`: Maximum iterations (default: 1000)
- `tol`: Convergence tolerance (default: 1e-7)

# Algorithm
Coordinate descent with modified soft-thresholding:
    βⱼ ← S(∑ᵢxᵢⱼrᵢ, nλα) / (∑ᵢxᵢⱼ² + nλ(1-α))

# Example
```julia
# α = 0.5 gives equal weight to L1 and L2
model = ElasticNet(0.1, 0.5)
fit_result = fit(model, X, y)
```

# Reference
Zou & Hastie (2005), Regularization and Variable Selection via the Elastic Net
"""
function fit(model::ElasticNet, X::AbstractMatrix{T},
             y::AbstractVector{T}; intercept::Bool=true,
             standardize::Bool=true, max_iter::Int=1000,
             tol::Real=1e-7) where T<:Real

    n = length(y)
    p_orig = size(X, 2)
    λ = model.λ
    α = model.α

    # Center y
    ȳ = mean(y)
    y_centered = y .- ȳ

    # Standardize X
    if standardize
        X_means = vec(mean(X, dims=1))
        X_sds = vec(std(X, dims=1))
        X_sds[X_sds .== 0] .= 1.0
        X_std = (X .- X_means') ./ X_sds'
    else
        X_means = zeros(T, p_orig)
        X_sds = ones(T, p_orig)
        X_std = X
    end

    # Pre-compute
    X_col_norms_sq = vec(sum(X_std.^2, dims=1))

    # Initialize
    β = zeros(T, p_orig)
    residuals = copy(y_centered)

    # Coordinate descent
    converged = false
    iter = 0

    for outer_iter in 1:max_iter
        iter = outer_iter
        β_old = copy(β)

        for j in 1:p_orig
            if X_col_norms_sq[j] == 0
                continue
            end

            residuals .+= X_std[:, j] .* β[j]

            ρ_j = X_std[:, j]' * residuals

            # Elastic net update
            β[j] = soft_threshold(ρ_j, n * λ * α) /
                   (X_col_norms_sq[j] + n * λ * (1 - α))

            residuals .-= X_std[:, j] .* β[j]
        end

        if maximum(abs.(β - β_old)) < tol
            converged = true
            break
        end
    end

    if !converged
        @warn "Elastic Net did not converge in $max_iter iterations"
    end

    # Transform back
    β_orig = β ./ X_sds
    β0 = ȳ - sum(X_means .* β_orig)

    if intercept
        β_hat = vcat(β0, β_orig)
        X_full = hcat(ones(T, n), X)
        p = p_orig + 1
    else
        β_hat = β_orig
        X_full = X
        p = p_orig
    end

    fitted_values = X_full * β_hat
    final_residuals = y - fitted_values

    n_nonzero = sum(abs.(β_orig) .> 0)
    df_model = n_nonzero + (intercept ? 1 : 0)
    df_residual = max(1, n - df_model)

    σ²_hat = sum(final_residuals.^2) / df_residual

    # Approximate covariance
    active = abs.(β_hat) .> 0
    if any(active)
        X_active = X_full[:, active]
        vcov_active = σ²_hat * inv(X_active' * X_active)
        vcov_β = zeros(T, p, p)
        vcov_β[active, active] = vcov_active
    else
        vcov_β = zeros(T, p, p)
    end

    loglik = -n/2 * log(2π) - n/2 * log(σ²_hat) - sum(final_residuals.^2) / (2 * σ²_hat)

    return ModelFit(
        model,
        β_hat,
        final_residuals,
        fitted_values,
        vcov_β,
        σ²_hat,
        loglik,
        n,
        df_model,
        converged=converged,
        iterations=iter
    )
end

# =============================================================================
# Cross-Validation
# =============================================================================

"""
    lasso_cv(X::AbstractMatrix, y::AbstractVector;
             λ_grid::Union{Nothing, AbstractVector}=nothing,
             nfolds::Int=10, intercept::Bool=true,
             standardize::Bool=true) -> NamedTuple

Select LASSO penalty λ via k-fold cross-validation.

# Returns
Named tuple with:
- `λ_min`: λ with minimum CV error
- `λ_1se`: Largest λ within 1 SE of minimum
- `cv_errors`: CV errors for each λ
- `cv_se`: Standard errors
- `λ_grid`: Grid of λ values
"""
function lasso_cv(X::AbstractMatrix{T}, y::AbstractVector{T};
                  λ_grid::Union{Nothing, AbstractVector}=nothing,
                  nfolds::Int=10, intercept::Bool=true,
                  standardize::Bool=true) where T<:Real

    n = length(y)
    p = size(X, 2)

    # Default λ grid (from max to small)
    if isnothing(λ_grid)
        λ_max = maximum(abs.(X' * (y .- mean(y)))) / n
        λ_min = λ_max * 1e-4
        λ_grid = reverse(10.0 .^ range(log10(λ_min), log10(λ_max), length=100))
    end

    n_λ = length(λ_grid)
    fold_ids = mod.(randperm(n), nfolds) .+ 1
    cv_mse = zeros(T, nfolds, n_λ)

    for fold in 1:nfolds
        test_idx = findall(==(fold), fold_ids)
        train_idx = findall(!=(fold), fold_ids)

        X_train, X_test = X[train_idx, :], X[test_idx, :]
        y_train, y_test = y[train_idx], y[test_idx]

        # Warm start path
        β_warm = zeros(T, p)

        for (j, λ) in enumerate(λ_grid)
            model = LassoRegression(λ)
            fit_result = fit(model, X_train, y_train,
                           intercept=intercept, standardize=standardize)

            y_pred = predict(fit_result, X_test, intercept=intercept)
            cv_mse[fold, j] = mean((y_test - y_pred).^2)
        end
    end

    cv_errors = vec(mean(cv_mse, dims=1))
    cv_se = vec(std(cv_mse, dims=1)) / sqrt(nfolds)

    idx_min = argmin(cv_errors)
    λ_min = λ_grid[idx_min]

    threshold = cv_errors[idx_min] + cv_se[idx_min]
    λ_1se_idx = findfirst(cv_errors .<= threshold)
    λ_1se = λ_grid[λ_1se_idx]

    return (
        λ_min = λ_min,
        λ_1se = λ_1se,
        cv_errors = cv_errors,
        cv_se = cv_se,
        λ_grid = λ_grid
    )
end

# =============================================================================
# LASSO Path
# =============================================================================

"""
    lasso_path(X::AbstractMatrix, y::AbstractVector;
               λ_grid::Union{Nothing, AbstractVector}=nothing,
               intercept::Bool=true, standardize::Bool=true) -> NamedTuple

Compute the full LASSO regularization path.

Uses warm starts for efficiency: coefficients from larger λ
initialize the solution for smaller λ.

# Returns
Named tuple with:
- `λ_grid`: Penalty values (descending)
- `coefficients`: Matrix of coefficients (p × n_λ)
- `n_nonzero`: Number of non-zero coefficients for each λ
"""
function lasso_path(X::AbstractMatrix{T}, y::AbstractVector{T};
                    λ_grid::Union{Nothing, AbstractVector}=nothing,
                    intercept::Bool=true, standardize::Bool=true) where T<:Real

    n, p = size(X)

    if isnothing(λ_grid)
        λ_max = maximum(abs.(X' * (y .- mean(y)))) / n
        λ_min = λ_max * 1e-4
        λ_grid = reverse(10.0 .^ range(log10(λ_min), log10(λ_max), length=100))
    end

    n_λ = length(λ_grid)
    p_full = intercept ? p + 1 : p

    coefficients = Matrix{T}(undef, p_full, n_λ)
    n_nonzero = Vector{Int}(undef, n_λ)

    for (j, λ) in enumerate(λ_grid)
        model = LassoRegression(λ)
        fit_result = fit(model, X, y, intercept=intercept, standardize=standardize)
        coefficients[:, j] = fit_result.coefficients

        if intercept
            n_nonzero[j] = sum(abs.(fit_result.coefficients[2:end]) .> 0)
        else
            n_nonzero[j] = sum(abs.(fit_result.coefficients) .> 0)
        end
    end

    return (
        λ_grid = λ_grid,
        coefficients = coefficients,
        n_nonzero = n_nonzero
    )
end

# =============================================================================
# Prediction
# =============================================================================

"""
    predict(fit::ModelFit{LassoRegression}, X_new::AbstractMatrix;
            intercept::Bool=true) -> Vector

Generate predictions from a fitted LASSO model.
"""
function predict(fit::ModelFit{LassoRegression, T},
                 X_new::AbstractMatrix{T}; intercept::Bool=true) where T<:Real
    if intercept
        X_full = hcat(ones(T, size(X_new, 1)), X_new)
    else
        X_full = X_new
    end
    return X_full * fit.coefficients
end

"""
    predict(fit::ModelFit{ElasticNet}, X_new::AbstractMatrix;
            intercept::Bool=true) -> Vector

Generate predictions from a fitted Elastic Net model.
"""
function predict(fit::ModelFit{ElasticNet, T},
                 X_new::AbstractMatrix{T}; intercept::Bool=true) where T<:Real
    if intercept
        X_full = hcat(ones(T, size(X_new, 1)), X_new)
    else
        X_full = X_new
    end
    return X_full * fit.coefficients
end

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, fit::ModelFit{LassoRegression})
    println(io, "LASSO Regression")
    println(io, "="^40)
    @printf(io, "Penalty λ: %.6f\n", fit.model.λ)
    println(io, "Observations: $(fit.n)")
    n_nonzero = sum(abs.(fit.coefficients) .> 0)
    println(io, "Non-zero coefficients: $n_nonzero")
    println(io, "Converged: $(fit.converged) ($(fit.iterations) iterations)")
    println(io, "")
    @printf(io, "Residual std error: %.4f\n", sqrt(fit.sigma2))
end

function Base.show(io::IO, fit::ModelFit{ElasticNet})
    println(io, "Elastic Net Regression")
    println(io, "="^40)
    @printf(io, "Penalty λ: %.6f, Mixing α: %.2f\n", fit.model.λ, fit.model.α)
    println(io, "Observations: $(fit.n)")
    n_nonzero = sum(abs.(fit.coefficients) .> 0)
    println(io, "Non-zero coefficients: $n_nonzero")
    println(io, "Converged: $(fit.converged) ($(fit.iterations) iterations)")
end
