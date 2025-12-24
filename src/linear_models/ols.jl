# =============================================================================
# ols.jl - Ordinary Least Squares regression
# =============================================================================
#
# This module implements ordinary least squares (OLS) regression, the foundation
# for understanding more complex linear models in statistical genetics.
#
# OLS finds β that minimizes ∑(yᵢ - xᵢ'β)², yielding:
#     β̂ = (X'X)⁻¹X'y
#
# Author: StatisticalLearningGenetics Development Team
# Reference: Sorensen & Gianola (2019), Chapter 4: Linear Models
# =============================================================================

using LinearAlgebra
using Statistics

# =============================================================================
# Core OLS Implementation
# =============================================================================

"""
    fit(::Type{OrdinaryLeastSquares}, X::AbstractMatrix, y::AbstractVector;
        intercept::Bool=true) -> ModelFit

Fit an ordinary least squares linear regression model.

# Model
    y = Xβ + ε
    ε ~ N(0, σ²I)

# Arguments
- `X`: Design matrix (n × p), not including intercept
- `y`: Response vector (n × 1)
- `intercept`: If true, add intercept column to X (default: true)

# Returns
`ModelFit` object containing:
- Estimated coefficients β̂
- Residuals e = y - Xβ̂
- Fitted values ŷ = Xβ̂
- Variance-covariance matrix of β̂
- Residual variance estimate σ̂²
- Log-likelihood

# Algorithm
Uses QR decomposition for numerical stability:
    X = QR, β̂ = R⁻¹Q'y

# Example
```julia
# Simulated data
n, p = 100, 5
X = randn(n, p)
β_true = [1.0, 2.0, -1.0, 0.5, 1.5]
y = X * β_true + 0.5 * randn(n)

# Fit model
fit_result = fit(OrdinaryLeastSquares, X, y)

# Access results
println("Coefficients: ", fit_result.coefficients)
println("R²: ", r_squared(fit_result))
```

# Reference
Sorensen & Gianola (2019), Section 4.2
"""
function fit(::Type{OrdinaryLeastSquares}, X::AbstractMatrix{T},
             y::AbstractVector{T}; intercept::Bool=true) where T<:Real

    n = length(y)
    p_orig = size(X, 2)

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

    # Check for rank deficiency
    if rank(X_full) < p
        @warn "Design matrix is rank deficient. Consider using ridge regression."
    end

    # QR decomposition for numerical stability
    qr_result = qr(X_full)
    Q = Matrix(qr_result.Q)[:, 1:p]
    R = qr_result.R[1:p, 1:p]

    # Solve for coefficients: β̂ = R⁻¹Q'y
    Qty = Q' * y
    β_hat = R \ Qty

    # Fitted values and residuals
    fitted_values = X_full * β_hat
    residuals = y - fitted_values

    # Residual variance (unbiased estimate)
    df_residual = n - p
    σ²_hat = sum(residuals.^2) / df_residual

    # Variance-covariance matrix of β̂
    # Var(β̂) = σ²(X'X)⁻¹ = σ² R⁻¹R⁻ᵀ
    R_inv = inv(R)
    vcov_β = σ²_hat * (R_inv * R_inv')

    # Log-likelihood
    loglik = -n/2 * log(2π) - n/2 * log(σ²_hat) - sum(residuals.^2) / (2 * σ²_hat)

    return ModelFit(
        OrdinaryLeastSquares(),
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

# Convenience method
fit(::OrdinaryLeastSquares, X::AbstractMatrix, y::AbstractVector; kwargs...) =
    fit(OrdinaryLeastSquares, X, y; kwargs...)

# =============================================================================
# Model Predictions
# =============================================================================

"""
    predict(fit::ModelFit{OrdinaryLeastSquares}, X_new::AbstractMatrix;
            intercept::Bool=true, interval::Symbol=:none,
            level::Real=0.95) -> Union{Vector, NamedTuple}

Generate predictions from a fitted OLS model.

# Arguments
- `fit`: Fitted OLS model
- `X_new`: New design matrix (m × p)
- `intercept`: If true, add intercept column (default: true)
- `interval`: Type of interval (:none, :confidence, :prediction)
- `level`: Confidence level for intervals (default: 0.95)

# Returns
If interval=:none, returns vector of predicted values.
Otherwise, returns NamedTuple with:
- `pred`: Point predictions
- `lower`: Lower interval bounds
- `upper`: Upper interval bounds

# Intervals
- Confidence interval: Uncertainty in E[y|x] = x'β
- Prediction interval: Uncertainty in y|x = x'β + ε (includes residual variance)

# Example
```julia
# Point predictions
y_pred = predict(fit_result, X_new)

# With prediction intervals
result = predict(fit_result, X_new, interval=:prediction, level=0.95)
y_pred = result.pred
lower = result.lower
upper = result.upper
```
"""
function predict(fit::ModelFit{OrdinaryLeastSquares, T}, X_new::AbstractMatrix{T};
                 intercept::Bool=true, interval::Symbol=:none,
                 level::Real=0.95) where T<:Real

    # Add intercept
    if intercept
        X_full = hcat(ones(T, size(X_new, 1)), X_new)
    else
        X_full = X_new
    end

    m = size(X_full, 1)
    p = length(fit.coefficients)

    size(X_full, 2) == p || throw(DimensionMismatch(
        "X_new has $(size(X_full, 2)) columns but model has $p parameters"
    ))

    # Point predictions
    pred = X_full * fit.coefficients

    if interval == :none
        return pred
    end

    # Standard errors
    # For E[y|x]: se² = x'(X'X)⁻¹x σ²
    # For y|x: se² = x'(X'X)⁻¹x σ² + σ²

    se_mean = Vector{T}(undef, m)
    for i in 1:m
        xi = X_full[i, :]
        se_mean[i] = sqrt(xi' * fit.vcov * xi)
    end

    # Critical value
    α = 1 - level
    t_crit = quantile(TDist(fit.n - fit.p), 1 - α/2)

    if interval == :confidence
        lower = pred .- t_crit .* se_mean
        upper = pred .+ t_crit .* se_mean
    elseif interval == :prediction
        se_pred = sqrt.(se_mean.^2 .+ fit.sigma2)
        lower = pred .- t_crit .* se_pred
        upper = pred .+ t_crit .* se_pred
    else
        throw(ArgumentError("interval must be :none, :confidence, or :prediction"))
    end

    return (pred=pred, lower=lower, upper=upper)
end

# =============================================================================
# Model Diagnostics
# =============================================================================

"""
    r_squared(fit::ModelFit) -> Real

Compute the coefficient of determination R².

R² = 1 - SS_res / SS_tot = 1 - ∑(yᵢ - ŷᵢ)² / ∑(yᵢ - ȳ)²

Measures the proportion of variance in y explained by the model.

# Properties
- R² ∈ [0, 1] for models with intercept
- R² = 1 means perfect fit
- R² = 0 means model explains no more than the mean

# Warning
R² always increases with more predictors. Use adjusted R² for model comparison.
"""
function r_squared(fit::ModelFit)
    y = fit.fitted_values + fit.residuals
    ȳ = mean(y)
    ss_tot = sum((y .- ȳ).^2)
    ss_res = sum(fit.residuals.^2)
    return 1 - ss_res / ss_tot
end

"""
    adjusted_r_squared(fit::ModelFit) -> Real

Compute the adjusted R² that penalizes for number of predictors.

Adjusted R² = 1 - (1 - R²)(n - 1)/(n - p)

# Properties
- Penalizes for additional predictors
- Can decrease when adding irrelevant predictors
- Better for model selection than R²
"""
function adjusted_r_squared(fit::ModelFit)
    r2 = r_squared(fit)
    n = fit.n
    p = fit.p
    return 1 - (1 - r2) * (n - 1) / (n - p)
end

"""
    residual_standard_error(fit::ModelFit) -> Real

Compute the residual standard error (estimate of σ).

RSE = √(RSS/(n-p)) where RSS = ∑eᵢ²
"""
function residual_standard_error(fit::ModelFit)
    return sqrt(fit.sigma2)
end

"""
    leverage(X::AbstractMatrix) -> Vector

Compute leverage values (diagonal of hat matrix).

The hat matrix H = X(X'X)⁻¹X' projects y onto the column space of X.
Leverage hᵢᵢ measures how far xᵢ is from the center of the data.

# Properties
- hᵢᵢ ∈ [1/n, 1]
- ∑hᵢᵢ = p (sum equals number of parameters)
- High leverage (hᵢᵢ > 2p/n) indicates influential x-values
"""
function leverage(X::AbstractMatrix{T}) where T<:Real
    H = X * inv(X' * X) * X'
    return diag(H)
end

"""
    leverage(fit::ModelFit, X::AbstractMatrix) -> Vector

Compute leverage values for a fitted model.
"""
function leverage(fit::ModelFit, X::AbstractMatrix)
    return leverage(X)
end

"""
    studentized_residuals(fit::ModelFit, X::AbstractMatrix) -> Vector

Compute internally studentized residuals.

    rᵢ = eᵢ / (s √(1 - hᵢᵢ))

where eᵢ is the residual, s is the residual standard error,
and hᵢᵢ is the leverage.

# Properties
- Approximately t-distributed under normality
- |rᵢ| > 2 suggests possible outlier
"""
function studentized_residuals(fit::ModelFit, X::AbstractMatrix)
    e = fit.residuals
    s = sqrt(fit.sigma2)
    h = leverage(X)
    return e ./ (s .* sqrt.(1 .- h))
end

"""
    cooks_distance(fit::ModelFit, X::AbstractMatrix) -> Vector

Compute Cook's distance for each observation.

Cook's distance measures the influence of observation i on all fitted values.

    Dᵢ = rᵢ² × (hᵢᵢ / (1 - hᵢᵢ)) / p

# Properties
- Dᵢ > 1 suggests highly influential observation
- Dᵢ > 4/n is often used as a threshold
"""
function cooks_distance(fit::ModelFit, X::AbstractMatrix)
    r = studentized_residuals(fit, X)
    h = leverage(X)
    p = fit.p
    return (r.^2 / p) .* (h ./ (1 .- h))
end

"""
    vif(X::AbstractMatrix; intercept::Bool=true) -> Vector

Compute Variance Inflation Factors for each predictor.

VIF measures multicollinearity. For predictor j:
    VIFⱼ = 1 / (1 - R²ⱼ)

where R²ⱼ is the R² from regressing xⱼ on all other predictors.

# Interpretation
- VIF = 1: No correlation with other predictors
- VIF > 5: Moderate multicollinearity
- VIF > 10: High multicollinearity
"""
function vif(X::AbstractMatrix{T}; intercept::Bool=true) where T<:Real
    if intercept
        X_full = hcat(ones(T, size(X, 1)), X)
        start_col = 2  # Skip intercept
    else
        X_full = X
        start_col = 1
    end

    p = size(X_full, 2)
    vif_values = Vector{T}(undef, p - start_col + 1)

    for j in start_col:p
        # Regress xⱼ on all other columns
        xj = X_full[:, j]
        other_cols = setdiff(1:p, j)
        X_other = X_full[:, other_cols]

        fit_j = fit(OrdinaryLeastSquares, X_other, xj, intercept=false)
        r2_j = r_squared(fit_j)

        vif_values[j - start_col + 1] = 1 / (1 - r2_j)
    end

    return vif_values
end

# =============================================================================
# Statistical Tests
# =============================================================================

"""
    t_test(fit::ModelFit, j::Int) -> NamedTuple

Perform t-test for individual coefficient βⱼ.

Tests H₀: βⱼ = 0 vs H₁: βⱼ ≠ 0

# Returns
Named tuple with:
- `estimate`: β̂ⱼ
- `std_error`: SE(β̂ⱼ)
- `t_statistic`: t = β̂ⱼ / SE(β̂ⱼ)
- `p_value`: Two-sided p-value
- `ci_lower`: Lower bound of 95% CI
- `ci_upper`: Upper bound of 95% CI
"""
function t_test(fit::ModelFit, j::Int)
    1 ≤ j ≤ fit.p || throw(BoundsError("j must be between 1 and $(fit.p)"))

    estimate = fit.coefficients[j]
    std_error = sqrt(fit.vcov[j, j])
    t_stat = estimate / std_error
    df = fit.n - fit.p

    # Two-sided p-value
    p_value = 2 * (1 - cdf(TDist(df), abs(t_stat)))

    # 95% confidence interval
    t_crit = quantile(TDist(df), 0.975)
    ci_lower = estimate - t_crit * std_error
    ci_upper = estimate + t_crit * std_error

    return (
        estimate = estimate,
        std_error = std_error,
        t_statistic = t_stat,
        p_value = p_value,
        ci_lower = ci_lower,
        ci_upper = ci_upper
    )
end

"""
    f_test(fit::ModelFit) -> NamedTuple

Perform overall F-test for model significance.

Tests H₀: all βⱼ = 0 (except intercept) vs H₁: at least one βⱼ ≠ 0

# Returns
Named tuple with:
- `f_statistic`: F = (R²/p) / ((1-R²)/(n-p-1))
- `df1`: Degrees of freedom numerator (p)
- `df2`: Degrees of freedom denominator (n-p-1)
- `p_value`: P(F > observed)
"""
function f_test(fit::ModelFit)
    r2 = r_squared(fit)
    n = fit.n
    p = fit.p - 1  # Excluding intercept

    f_stat = (r2 / p) / ((1 - r2) / (n - p - 1))
    df1 = p
    df2 = n - p - 1

    p_value = 1 - cdf(FDist(df1, df2), f_stat)

    return (
        f_statistic = f_stat,
        df1 = df1,
        df2 = df2,
        p_value = p_value
    )
end

"""
    aic(fit::ModelFit) -> Real

Compute Akaike Information Criterion.

AIC = -2 log L + 2p

Lower AIC indicates better model (considering parsimony).
"""
function aic(fit::ModelFit)
    return -2 * fit.loglik + 2 * fit.p
end

"""
    bic(fit::ModelFit) -> Real

Compute Bayesian Information Criterion.

BIC = -2 log L + p log(n)

BIC penalizes complexity more than AIC for n > 7.
"""
function bic(fit::ModelFit)
    return -2 * fit.loglik + fit.p * log(fit.n)
end

# =============================================================================
# Display Methods
# =============================================================================

function Base.show(io::IO, fit::ModelFit{OrdinaryLeastSquares})
    println(io, "Ordinary Least Squares Regression")
    println(io, "="^40)
    println(io, "Number of observations: $(fit.n)")
    println(io, "Number of parameters: $(fit.p)")
    println(io, "")
    println(io, "Coefficients:")
    for (j, β) in enumerate(fit.coefficients)
        se = sqrt(fit.vcov[j, j])
        t = β / se
        @printf(io, "  β_%d = %8.4f (SE = %6.4f, t = %6.3f)\n", j, β, se, t)
    end
    println(io, "")
    @printf(io, "Residual standard error: %.4f\n", sqrt(fit.sigma2))
    @printf(io, "R-squared: %.4f\n", r_squared(fit))
    @printf(io, "Adjusted R-squared: %.4f\n", adjusted_r_squared(fit))
    @printf(io, "Log-likelihood: %.2f\n", fit.loglik)
    @printf(io, "AIC: %.2f\n", aic(fit))
    @printf(io, "BIC: %.2f\n", bic(fit))
end
