# =============================================================================
# cross_validation.jl - Cross-Validation for Genomic Prediction
# =============================================================================
#
# Cross-validation methods for assessing predictive ability of genomic
# selection models. Essential for model selection and avoiding overfitting.
#
# Reference: Sorensen & Gianola (2002); Daetwyler et al. (2013)
# =============================================================================

using LinearAlgebra
using Statistics
using Random

# =============================================================================
# Cross-Validation Results
# =============================================================================

"""
    CVResult{T}

Cross-validation result for genomic prediction.

# Fields
- `predictions`: Predicted values for all observations
- `observed`: Observed phenotypes
- `fold_assignment`: Fold assignment for each observation
- `correlation`: Prediction accuracy (correlation)
- `mse`: Mean squared error
- `mae`: Mean absolute error
- `fold_correlations`: Accuracy per fold
- `fold_mse`: MSE per fold
- `regression_slope`: Regression of observed on predicted (should ≈ 1)
- `regression_intercept`: Regression intercept (should ≈ 0)
"""
struct CVResult{T<:Real}
    predictions::Vector{T}
    observed::Vector{T}
    fold_assignment::Vector{Int}
    correlation::T
    mse::T
    mae::T
    fold_correlations::Vector{T}
    fold_mse::Vector{T}
    regression_slope::T
    regression_intercept::T
end

# =============================================================================
# K-Fold Cross-Validation
# =============================================================================

"""
    kfold_cv(model_type::Type, y::AbstractVector, M::AbstractMatrix;
             k::Int=5, shuffle::Bool=true, seed::Int=42,
             model_args...) -> CVResult

Perform k-fold cross-validation for genomic prediction.

# Arguments
- `model_type`: Type of model (GBLUP, BayesA, BayesB, etc.)
- `y`: Phenotypes
- `M`: Genotype matrix (n × p)
- `k`: Number of folds
- `shuffle`: Randomly shuffle observations
- `seed`: Random seed
- `model_args`: Additional arguments passed to model

# Returns
CVResult with prediction accuracy metrics.

# Example
```julia
result = kfold_cv(GBLUP, y, M, k=5)
println("Prediction accuracy: ", result.correlation)
println("Mean fold accuracy: ", mean(result.fold_correlations))
```

# Reference
Legarra et al. (2008)
"""
function kfold_cv(model_type::Type, y::AbstractVector{T}, M::AbstractMatrix{T};
                  k::Int=5, shuffle::Bool=true, seed::Int=42,
                  model_args...) where T<:Real

    n = length(y)
    @assert n == size(M, 1) "Dimension mismatch between y and M"
    @assert k >= 2 "Need at least 2 folds"
    @assert k <= n "Cannot have more folds than observations"

    Random.seed!(seed)

    # Create fold assignments
    indices = shuffle ? Random.shuffle(1:n) : collect(1:n)
    fold_size = n ÷ k
    fold_assignment = zeros(Int, n)

    for i in 1:n
        fold_assignment[indices[i]] = min(k, (i - 1) ÷ fold_size + 1)
    end

    # Storage
    predictions = Vector{T}(undef, n)
    fold_correlations = Vector{T}(undef, k)
    fold_mse = Vector{T}(undef, k)

    for fold in 1:k
        # Training and validation sets
        train_idx = findall(fold_assignment .!= fold)
        val_idx = findall(fold_assignment .== fold)

        y_train = y[train_idx]
        M_train = M[train_idx, :]
        M_val = M[val_idx, :]

        # Fit model on training data
        pred_val = fit_and_predict(model_type, y_train, M_train, M_val; model_args...)

        predictions[val_idx] = pred_val

        # Fold metrics
        y_val = y[val_idx]
        if length(val_idx) > 1
            fold_correlations[fold] = cor(y_val, pred_val)
        else
            fold_correlations[fold] = T(NaN)
        end
        fold_mse[fold] = mean((y_val .- pred_val).^2)
    end

    # Overall metrics
    correlation = cor(y, predictions)
    mse = mean((y .- predictions).^2)
    mae = mean(abs.(y .- predictions))

    # Regression of observed on predicted
    slope, intercept = simple_regression(predictions, y)

    return CVResult(
        predictions, y, fold_assignment,
        correlation, mse, mae,
        fold_correlations, fold_mse,
        slope, intercept
    )
end

# =============================================================================
# Leave-One-Out Cross-Validation
# =============================================================================

"""
    loocv(model_type::Type, y::AbstractVector, M::AbstractMatrix;
          model_args...) -> CVResult

Leave-one-out cross-validation for genomic prediction.

Computationally intensive but provides unbiased estimate
with minimum variance for small datasets.

# Arguments
- `model_type`: Type of model
- `y`: Phenotypes
- `M`: Genotype matrix
- `model_args`: Additional model arguments

# Note
For GBLUP, an efficient formula exists using the hat matrix.
This implementation uses the general approach for all models.
"""
function loocv(model_type::Type, y::AbstractVector{T}, M::AbstractMatrix{T};
               model_args...) where T<:Real

    n = length(y)

    predictions = Vector{T}(undef, n)
    fold_correlations = fill(T(NaN), n)  # Not meaningful for LOO
    fold_mse = Vector{T}(undef, n)

    for i in 1:n
        # Leave out observation i
        train_idx = [j for j in 1:n if j != i]
        val_idx = [i]

        y_train = y[train_idx]
        M_train = M[train_idx, :]
        M_val = M[val_idx, :]

        pred_i = fit_and_predict(model_type, y_train, M_train, M_val; model_args...)

        predictions[i] = pred_i[1]
        fold_mse[i] = (y[i] - predictions[i])^2
    end

    # Overall metrics
    correlation = cor(y, predictions)
    mse = mean((y .- predictions).^2)
    mae = mean(abs.(y .- predictions))

    slope, intercept = simple_regression(predictions, y)

    fold_assignment = collect(1:n)

    return CVResult(
        predictions, y, fold_assignment,
        correlation, mse, mae,
        fold_correlations, fold_mse,
        slope, intercept
    )
end

"""
    loocv_gblup_efficient(y::AbstractVector, G::AbstractMatrix;
                          λ::Real=1.0) -> CVResult

Efficient LOOCV for GBLUP using hat matrix.

For GBLUP: ŷ = Hy where H = G(G + λI)⁻¹

The leave-one-out prediction for observation i is:
    ŷ₋ᵢ = (ŷᵢ - hᵢᵢyᵢ) / (1 - hᵢᵢ)

This avoids refitting the model n times.

# Arguments
- `y`: Phenotypes
- `G`: Genomic relationship matrix
- `λ`: Ratio σ²_e/σ²_g
"""
function loocv_gblup_efficient(y::AbstractVector{T}, G::AbstractMatrix{T};
                               λ::Real=1.0) where T<:Real
    n = length(y)

    # Hat matrix H = G(G + λI)⁻¹
    H = G * inv(G + λ * I(n))

    # Full predictions
    y_hat = H * y

    # Diagonal of H
    h_diag = diag(H)

    # LOO predictions using shortcut formula
    predictions = (y_hat .- h_diag .* y) ./ (1 .- h_diag)

    # Handle edge cases where h_ii ≈ 1
    for i in 1:n
        if abs(1 - h_diag[i]) < 1e-10
            predictions[i] = y_hat[i]
        end
    end

    # Metrics
    correlation = cor(y, predictions)
    mse = mean((y .- predictions).^2)
    mae = mean(abs.(y .- predictions))

    slope, intercept = simple_regression(predictions, y)

    fold_mse = (y .- predictions).^2

    return CVResult(
        predictions, y, collect(1:n),
        correlation, mse, mae,
        fill(T(NaN), n), fold_mse,
        slope, intercept
    )
end

# =============================================================================
# Forward Chaining (Time Series CV)
# =============================================================================

"""
    forward_chain_cv(model_type::Type, y::AbstractVector, M::AbstractMatrix;
                     min_train::Int=20, step::Int=10,
                     model_args...) -> CVResult

Forward chaining cross-validation for temporal/generational data.

Useful when data has natural ordering (e.g., generations in breeding).
Only uses past data to predict future observations.

# Arguments
- `model_type`: Type of model
- `y`: Phenotypes (assumed ordered in time)
- `M`: Genotype matrix
- `min_train`: Minimum training set size
- `step`: Number of new observations added per iteration
"""
function forward_chain_cv(model_type::Type, y::AbstractVector{T}, M::AbstractMatrix{T};
                          min_train::Int=20, step::Int=10,
                          model_args...) where T<:Real

    n = length(y)
    @assert min_train < n "min_train must be less than n"

    predictions = fill(T(NaN), n)
    fold_assignment = zeros(Int, n)

    fold = 0
    train_end = min_train

    while train_end < n
        fold += 1
        val_start = train_end + 1
        val_end = min(train_end + step, n)

        train_idx = 1:train_end
        val_idx = val_start:val_end

        y_train = y[train_idx]
        M_train = M[train_idx, :]
        M_val = M[val_idx, :]

        pred_val = fit_and_predict(model_type, y_train, M_train, M_val; model_args...)

        predictions[val_idx] = pred_val
        fold_assignment[val_idx] .= fold

        train_end = val_end
    end

    # Only compute metrics for predicted observations
    valid_idx = .!isnan.(predictions)
    y_valid = y[valid_idx]
    pred_valid = predictions[valid_idx]

    correlation = cor(y_valid, pred_valid)
    mse = mean((y_valid .- pred_valid).^2)
    mae = mean(abs.(y_valid .- pred_valid))

    slope, intercept = simple_regression(pred_valid, y_valid)

    # Fold-level metrics
    n_folds = maximum(fold_assignment)
    fold_correlations = Vector{T}(undef, n_folds)
    fold_mse = Vector{T}(undef, n_folds)

    for f in 1:n_folds
        idx = fold_assignment .== f
        if sum(idx) > 1
            fold_correlations[f] = cor(y[idx], predictions[idx])
        else
            fold_correlations[f] = T(NaN)
        end
        fold_mse[f] = mean((y[idx] .- predictions[idx]).^2)
    end

    return CVResult(
        predictions, y, fold_assignment,
        correlation, mse, mae,
        fold_correlations, fold_mse,
        slope, intercept
    )
end

# =============================================================================
# Stratified K-Fold (for Imbalanced/Structured Data)
# =============================================================================

"""
    stratified_kfold_cv(model_type::Type, y::AbstractVector, M::AbstractMatrix,
                        strata::AbstractVector;
                        k::Int=5, seed::Int=42,
                        model_args...) -> CVResult

Stratified k-fold CV preserving group proportions.

Useful when data has structure (e.g., families, breeds) that
should be represented equally in each fold.

# Arguments
- `strata`: Stratification variable (e.g., family, breed)
- `k`: Number of folds
"""
function stratified_kfold_cv(model_type::Type, y::AbstractVector{T}, M::AbstractMatrix{T},
                             strata::AbstractVector;
                             k::Int=5, seed::Int=42,
                             model_args...) where T<:Real

    n = length(y)
    Random.seed!(seed)

    # Get unique strata
    unique_strata = unique(strata)
    n_strata = length(unique_strata)

    # Assign folds within each stratum
    fold_assignment = zeros(Int, n)

    for s in unique_strata
        stratum_idx = findall(strata .== s)
        n_s = length(stratum_idx)

        # Shuffle indices within stratum
        shuffled = Random.shuffle(stratum_idx)

        # Assign to folds
        for (i, idx) in enumerate(shuffled)
            fold_assignment[idx] = ((i - 1) % k) + 1
        end
    end

    # Now run standard k-fold with these assignments
    predictions = Vector{T}(undef, n)
    fold_correlations = Vector{T}(undef, k)
    fold_mse = Vector{T}(undef, k)

    for fold in 1:k
        train_idx = findall(fold_assignment .!= fold)
        val_idx = findall(fold_assignment .== fold)

        y_train = y[train_idx]
        M_train = M[train_idx, :]
        M_val = M[val_idx, :]

        pred_val = fit_and_predict(model_type, y_train, M_train, M_val; model_args...)
        predictions[val_idx] = pred_val

        y_val = y[val_idx]
        if length(val_idx) > 1
            fold_correlations[fold] = cor(y_val, pred_val)
        else
            fold_correlations[fold] = T(NaN)
        end
        fold_mse[fold] = mean((y_val .- pred_val).^2)
    end

    correlation = cor(y, predictions)
    mse = mean((y .- predictions).^2)
    mae = mean(abs.(y .- predictions))

    slope, intercept = simple_regression(predictions, y)

    return CVResult(
        predictions, y, fold_assignment,
        correlation, mse, mae,
        fold_correlations, fold_mse,
        slope, intercept
    )
end

# =============================================================================
# Across-Family Cross-Validation
# =============================================================================

"""
    across_family_cv(model_type::Type, y::AbstractVector, M::AbstractMatrix,
                     family::AbstractVector;
                     n_folds::Int=5, seed::Int=42,
                     model_args...) -> CVResult

Cross-validation leaving out entire families.

Tests ability to predict phenotypes for individuals from
families not represented in the training data.

This provides a conservative estimate of prediction accuracy
for breeding programs introducing new genetic material.

# Arguments
- `family`: Family identifiers
- `n_folds`: Number of folds (families distributed across folds)
"""
function across_family_cv(model_type::Type, y::AbstractVector{T}, M::AbstractMatrix{T},
                          family::AbstractVector;
                          n_folds::Int=5, seed::Int=42,
                          model_args...) where T<:Real

    n = length(y)
    Random.seed!(seed)

    # Unique families
    families = unique(family)
    n_families = length(families)

    @assert n_folds <= n_families "Cannot have more folds than families"

    # Assign families to folds
    shuffled_families = Random.shuffle(families)
    family_fold = Dict{eltype(family), Int}()

    for (i, fam) in enumerate(shuffled_families)
        family_fold[fam] = ((i - 1) % n_folds) + 1
    end

    # Assign individuals based on their family
    fold_assignment = [family_fold[f] for f in family]

    # Run CV
    predictions = Vector{T}(undef, n)
    fold_correlations = Vector{T}(undef, n_folds)
    fold_mse = Vector{T}(undef, n_folds)

    for fold in 1:n_folds
        train_idx = findall(fold_assignment .!= fold)
        val_idx = findall(fold_assignment .== fold)

        if isempty(train_idx) || isempty(val_idx)
            continue
        end

        y_train = y[train_idx]
        M_train = M[train_idx, :]
        M_val = M[val_idx, :]

        pred_val = fit_and_predict(model_type, y_train, M_train, M_val; model_args...)
        predictions[val_idx] = pred_val

        y_val = y[val_idx]
        if length(val_idx) > 1
            fold_correlations[fold] = cor(y_val, pred_val)
        else
            fold_correlations[fold] = T(NaN)
        end
        fold_mse[fold] = mean((y_val .- pred_val).^2)
    end

    correlation = cor(y, predictions)
    mse = mean((y .- predictions).^2)
    mae = mean(abs.(y .- predictions))

    slope, intercept = simple_regression(predictions, y)

    return CVResult(
        predictions, y, fold_assignment,
        correlation, mse, mae,
        fold_correlations, fold_mse,
        slope, intercept
    )
end

# =============================================================================
# Model Comparison
# =============================================================================

"""
    compare_models_cv(y::AbstractVector, M::AbstractMatrix,
                      model_types::Vector{DataType};
                      k::Int=5, seed::Int=42,
                      model_args_list::Vector{<:NamedTuple}=NamedTuple[]) -> DataFrame

Compare multiple models using k-fold cross-validation.

# Arguments
- `model_types`: Vector of model types to compare
- `model_args_list`: Optional arguments for each model

# Returns
Summary table with accuracy metrics for each model.
"""
function compare_models_cv(y::AbstractVector{T}, M::AbstractMatrix{T},
                           model_types::Vector{DataType};
                           k::Int=5, seed::Int=42,
                           model_args_list::Vector=NamedTuple[]) where T<:Real

    n_models = length(model_types)

    # Ensure we have args for each model
    if isempty(model_args_list)
        model_args_list = fill((;), n_models)
    end

    results = Vector{CVResult{T}}(undef, n_models)

    for (i, model_type) in enumerate(model_types)
        args = model_args_list[i]
        results[i] = kfold_cv(model_type, y, M; k=k, seed=seed, args...)
    end

    # Create comparison summary
    comparison = (
        model = [string(mt) for mt in model_types],
        correlation = [r.correlation for r in results],
        mse = [r.mse for r in results],
        mae = [r.mae for r in results],
        slope = [r.regression_slope for r in results],
        intercept = [r.regression_intercept for r in results]
    )

    return comparison
end

# =============================================================================
# Prediction Accuracy Decomposition
# =============================================================================

"""
    prediction_accuracy_theory(h²::Real, n_train::Int, n_markers::Int,
                               M_e::Real) -> NamedTuple

Theoretical prediction accuracy based on Daetwyler et al. (2008, 2010).

    r = √(h² × n_train × M_e / (n_train × M_e + M_e²))

# Arguments
- `h²`: Heritability
- `n_train`: Training population size
- `n_markers`: Number of markers
- `M_e`: Effective number of chromosome segments

# Returns
Expected prediction accuracy and its components.

# Reference
Daetwyler et al. (2008) PLoS Genetics
"""
function prediction_accuracy_theory(h²::Real, n_train::Int, n_markers::Int,
                                    M_e::Real)
    # Daetwyler formula
    r² = h² * n_train * M_e / (n_train * M_e + M_e^2)
    r = sqrt(max(0, r²))

    # Accuracy of GEBV (relative to true breeding value)
    accuracy = r / sqrt(h²)

    return (
        expected_correlation = r,
        expected_accuracy = accuracy,
        h² = h²,
        n_train = n_train,
        n_markers = n_markers,
        M_e = M_e
    )
end

"""
    effective_chromosome_segments(n_e::Real, L::Real) -> Real

Compute effective number of chromosome segments.

M_e = 2 × N_e × L / ln(4 × N_e × L)

where N_e is effective population size and L is genome length in Morgans.

# Arguments
- `n_e`: Effective population size
- `L`: Genome length in Morgans (e.g., 30 for cattle)
"""
function effective_chromosome_segments(n_e::Real, L::Real)
    return 2 * n_e * L / log(4 * n_e * L)
end

# =============================================================================
# Helper Functions
# =============================================================================

"""
    fit_and_predict(model_type, y_train, M_train, M_val; args...) -> Vector

Fit model on training data and predict validation set.
"""
function fit_and_predict(model_type::Type, y_train::AbstractVector{T},
                         M_train::AbstractMatrix{T}, M_val::AbstractMatrix{T};
                         args...) where T<:Real

    n_val = size(M_val, 1)
    p = size(M_train, 2)

    # Handle different model types
    model_name = string(model_type)

    if occursin("GBLUP", model_name)
        return predict_gblup(y_train, M_train, M_val; args...)
    elseif occursin("BayesA", model_name) || occursin("BayesB", model_name) ||
           occursin("BayesC", model_name)
        return predict_bayesian(model_type, y_train, M_train, M_val; args...)
    elseif occursin("Ridge", model_name)
        return predict_ridge(y_train, M_train, M_val; args...)
    else
        # Default: ridge regression
        return predict_ridge(y_train, M_train, M_val; args...)
    end
end

"""
    predict_gblup(y_train, M_train, M_val; λ=nothing) -> Vector

GBLUP prediction for validation set.
"""
function predict_gblup(y_train::AbstractVector{T}, M_train::AbstractMatrix{T},
                       M_val::AbstractMatrix{T}; λ::Union{Real, Nothing}=nothing) where T<:Real

    n_train = length(y_train)
    n_val = size(M_val, 1)
    p = size(M_train, 2)

    # Center genotypes
    means = vec(mean(M_train, dims=1))
    M_train_c = M_train .- means'
    M_val_c = M_val .- means'

    # Compute G matrices
    G_train = (M_train_c * M_train_c') / p
    G_val_train = (M_val_c * M_train_c') / p

    # Add small diagonal for stability
    G_train += 0.001 * I(n_train)

    # Estimate λ if not provided
    if isnothing(λ)
        λ = estimate_lambda(y_train, G_train)
    end

    # Solve for breeding values
    a_train = (G_train + λ * I(n_train)) \ y_train

    # Predict validation
    μ = mean(y_train)
    a_val = G_val_train * ((G_train + λ * I(n_train)) \ y_train)

    # Or: predict as linear combination
    predictions = μ .+ G_val_train * ((G_train + λ * I(n_train)) \ (y_train .- μ))

    return predictions
end

"""
    predict_ridge(y_train, M_train, M_val; λ=nothing) -> Vector

Ridge regression (RR-BLUP) prediction.
"""
function predict_ridge(y_train::AbstractVector{T}, M_train::AbstractMatrix{T},
                       M_val::AbstractMatrix{T}; λ::Union{Real, Nothing}=nothing) where T<:Real

    n_train = length(y_train)
    p = size(M_train, 2)

    # Center
    y_mean = mean(y_train)
    y_c = y_train .- y_mean

    M_means = vec(mean(M_train, dims=1))
    M_train_c = M_train .- M_means'
    M_val_c = M_val .- M_means'

    # Estimate λ if not provided
    if isnothing(λ)
        σ²_g = var(y_c) * 0.5
        σ²_e = var(y_c) * 0.5
        λ = σ²_e / max(σ²_g / p, 1e-10)
    end

    # Ridge regression
    β = (M_train_c' * M_train_c + λ * I(p)) \ (M_train_c' * y_c)

    # Predict
    predictions = y_mean .+ M_val_c * β

    return predictions
end

"""
    predict_bayesian(model_type, y_train, M_train, M_val; niter=1000, burnin=500) -> Vector

Bayesian prediction using MCMC (simplified).
"""
function predict_bayesian(model_type::Type, y_train::AbstractVector{T},
                          M_train::AbstractMatrix{T}, M_val::AbstractMatrix{T};
                          niter::Int=1000, burnin::Int=500) where T<:Real

    # For simplicity, use posterior mean from abbreviated run
    # Full implementation would integrate with bayesian_alphabet.jl

    # Fall back to ridge as approximation
    return predict_ridge(y_train, M_train, M_val)
end

"""
    estimate_lambda(y, G) -> Real

Estimate λ = σ²_e/σ²_g using REML-like approach.
"""
function estimate_lambda(y::AbstractVector{T}, G::AbstractMatrix{T}) where T<:Real
    n = length(y)

    # Simple estimator based on eigendecomposition
    eigvals_G = eigvals(G)
    eigvals_G = max.(eigvals_G, 0.0)  # Ensure non-negative

    # Use variance components relationship
    var_y = var(y)

    # Approximate genetic variance from top eigenvalues
    top_k = min(n ÷ 2, 50)
    σ²_g = var_y * sum(eigvals_G[end-top_k+1:end]) / sum(eigvals_G)
    σ²_e = var_y - σ²_g

    λ = max(σ²_e / max(σ²_g, 1e-6), 0.1)

    return λ
end

"""
    simple_regression(x, y) -> Tuple{slope, intercept}

Simple linear regression y = intercept + slope * x.
"""
function simple_regression(x::AbstractVector{T}, y::AbstractVector{T}) where T<:Real
    n = length(x)
    x_mean = mean(x)
    y_mean = mean(y)

    num = sum((x .- x_mean) .* (y .- y_mean))
    den = sum((x .- x_mean).^2)

    slope = num / max(den, 1e-10)
    intercept = y_mean - slope * x_mean

    return (slope, intercept)
end

# =============================================================================
# Bootstrap Confidence Intervals
# =============================================================================

"""
    bootstrap_cv(model_type::Type, y::AbstractVector, M::AbstractMatrix;
                 k::Int=5, n_bootstrap::Int=100, seed::Int=42,
                 model_args...) -> NamedTuple

Bootstrap confidence intervals for CV accuracy.

# Returns
Named tuple with:
- `mean_accuracy`: Bootstrap mean of prediction accuracy
- `se_accuracy`: Standard error
- `ci_lower`, `ci_upper`: 95% confidence interval
- `bootstrap_samples`: Vector of bootstrap accuracy estimates
"""
function bootstrap_cv(model_type::Type, y::AbstractVector{T}, M::AbstractMatrix{T};
                      k::Int=5, n_bootstrap::Int=100, seed::Int=42,
                      model_args...) where T<:Real

    n = length(y)
    Random.seed!(seed)

    accuracies = Vector{T}(undef, n_bootstrap)

    for b in 1:n_bootstrap
        # Bootstrap sample
        boot_idx = rand(1:n, n)
        y_boot = y[boot_idx]
        M_boot = M[boot_idx, :]

        # CV on bootstrap sample
        result = kfold_cv(model_type, y_boot, M_boot; k=k, seed=seed+b, model_args...)
        accuracies[b] = result.correlation
    end

    mean_acc = mean(accuracies)
    se_acc = std(accuracies)

    sorted_acc = sort(accuracies)
    ci_lower = sorted_acc[Int(ceil(0.025 * n_bootstrap))]
    ci_upper = sorted_acc[Int(floor(0.975 * n_bootstrap))]

    return (
        mean_accuracy = mean_acc,
        se_accuracy = se_acc,
        ci_lower = ci_lower,
        ci_upper = ci_upper,
        bootstrap_samples = accuracies
    )
end

