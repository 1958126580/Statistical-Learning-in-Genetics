# =============================================================================
# plotting.jl - Visualization Utilities for Statistical Genetics
# =============================================================================
#
# Functions to generate data for visualization of statistical genetics
# analyses. Designed to work with various plotting backends.
#
# Note: This module provides data preparation rather than actual plots,
# allowing users to use their preferred plotting package (Plots.jl,
# Makie.jl, etc.)
#
# =============================================================================

using Statistics
using LinearAlgebra

# =============================================================================
# MCMC Diagnostics Plots Data
# =============================================================================

"""
    trace_plot_data(samples::AbstractVector; thin::Int=1) -> NamedTuple

Prepare data for MCMC trace plot.

# Returns
Named tuple with:
- `iterations`: Iteration numbers
- `values`: Sample values
- `mean`: Running mean
"""
function trace_plot_data(samples::AbstractVector{T}; thin::Int=1) where T<:Real
    n = length(samples)
    indices = 1:thin:n
    thinned = samples[indices]

    # Running mean
    running_mean = Vector{T}(undef, length(indices))
    cumsum = zero(T)
    for (i, idx) in enumerate(indices)
        cumsum += samples[idx]
        running_mean[i] = cumsum / i
    end

    return (
        iterations = collect(indices),
        values = thinned,
        running_mean = running_mean,
        overall_mean = mean(samples)
    )
end

"""
    density_plot_data(samples::AbstractVector; n_bins::Int=50) -> NamedTuple

Prepare data for posterior density plot.

# Returns
Named tuple with:
- `x`: Bin centers
- `density`: Density estimates
- `hpd_lower`, `hpd_upper`: 95% HPD interval bounds
"""
function density_plot_data(samples::AbstractVector{T}; n_bins::Int=50) where T<:Real
    n = length(samples)

    min_val = minimum(samples)
    max_val = maximum(samples)
    range = max_val - min_val

    # Extend range slightly
    min_val -= 0.05 * range
    max_val += 0.05 * range

    bin_width = (max_val - min_val) / n_bins

    x = [min_val + (i - 0.5) * bin_width for i in 1:n_bins]
    counts = zeros(Int, n_bins)

    for val in samples
        bin = Int(floor((val - min_val) / bin_width)) + 1
        bin = clamp(bin, 1, n_bins)
        counts[bin] += 1
    end

    density = counts ./ (n * bin_width)

    # HPD interval
    sorted = sort(samples)
    n_in_hpd = Int(ceil(0.95 * n))

    best_width = Inf
    hpd_lower = sorted[1]
    hpd_upper = sorted[end]

    for i in 1:(n - n_in_hpd + 1)
        width = sorted[i + n_in_hpd - 1] - sorted[i]
        if width < best_width
            best_width = width
            hpd_lower = sorted[i]
            hpd_upper = sorted[i + n_in_hpd - 1]
        end
    end

    return (
        x = x,
        density = density,
        mean = mean(samples),
        median = median(samples),
        hpd_lower = hpd_lower,
        hpd_upper = hpd_upper
    )
end

"""
    autocorrelation_plot_data(samples::AbstractVector; max_lag::Int=50) -> NamedTuple

Prepare data for autocorrelation plot.

# Returns
Named tuple with:
- `lags`: Lag values
- `acf`: Autocorrelation values
- `ci_upper`, `ci_lower`: Approximate 95% CI bounds
"""
function autocorrelation_plot_data(samples::AbstractVector{T};
                                   max_lag::Int=50) where T<:Real
    n = length(samples)
    max_lag = min(max_lag, n - 1)

    μ = mean(samples)
    σ² = var(samples)

    acf = Vector{T}(undef, max_lag + 1)
    acf[1] = one(T)  # lag 0

    for k in 1:max_lag
        cov_k = zero(T)
        for t in 1:(n - k)
            cov_k += (samples[t] - μ) * (samples[t + k] - μ)
        end
        acf[k + 1] = cov_k / ((n - k) * σ²)
    end

    # Approximate 95% CI for white noise
    ci_bound = 1.96 / sqrt(n)

    return (
        lags = collect(0:max_lag),
        acf = acf,
        ci_upper = ci_bound,
        ci_lower = -ci_bound
    )
end

"""
    geweke_plot_data(samples::AbstractVector; n_windows::Int=20) -> NamedTuple

Prepare data for Geweke convergence plot.

Computes z-scores for first vs. sliding windows.
"""
function geweke_plot_data(samples::AbstractVector{T}; n_windows::Int=20) where T<:Real
    n = length(samples)
    first_n = Int(floor(0.1 * n))
    first_samples = samples[1:first_n]
    μ_first = mean(first_samples)
    var_first = var(first_samples) / first_n

    window_starts = range(Int(floor(0.5 * n)), n - first_n, length=n_windows)
    z_scores = Vector{T}(undef, n_windows)

    for (i, start) in enumerate(window_starts)
        start_idx = Int(floor(start))
        last_samples = samples[start_idx:end]
        μ_last = mean(last_samples)
        var_last = var(last_samples) / length(last_samples)

        z_scores[i] = (μ_first - μ_last) / sqrt(var_first + var_last)
    end

    return (
        window_starts = collect(window_starts),
        z_scores = z_scores,
        critical_value = 1.96
    )
end

# =============================================================================
# Genetic Relationship Visualization Data
# =============================================================================

"""
    relationship_heatmap_data(A::AbstractMatrix; ids::Vector{String}=String[]) -> NamedTuple

Prepare data for relationship matrix heatmap.
"""
function relationship_heatmap_data(A::AbstractMatrix{T};
                                   ids::Vector{String}=String[]) where T<:Real
    n = size(A, 1)

    if isempty(ids)
        ids = string.(1:n)
    end

    # Flatten for heatmap
    x = repeat(1:n, n)
    y = repeat(1:n, inner=n)
    z = vec(A')

    return (
        x = x,
        y = y,
        z = z,
        matrix = A,
        ids = ids,
        min_val = minimum(A),
        max_val = maximum(A)
    )
end

"""
    pedigree_plot_data(ped::Pedigree) -> NamedTuple

Prepare data for pedigree visualization.

Returns node positions and edge connections.
"""
function pedigree_plot_data(ped)
    n = length(ped.id)

    # Simple layout: assign generations
    generation = zeros(Int, n)
    id_to_idx = Dict(id => i for (i, id) in enumerate(ped.id))

    # Compute generations (founders = 0)
    changed = true
    while changed
        changed = false
        for i in 1:n
            sire_gen = isnothing(ped.sire[i]) ? -1 :
                       (haskey(id_to_idx, ped.sire[i]) ? generation[id_to_idx[ped.sire[i]]] : -1)
            dam_gen = isnothing(ped.dam[i]) ? -1 :
                      (haskey(id_to_idx, ped.dam[i]) ? generation[id_to_idx[ped.dam[i]]] : -1)

            new_gen = max(sire_gen, dam_gen) + 1
            if new_gen > generation[i]
                generation[i] = new_gen
                changed = true
            end
        end
    end

    # Assign x positions within generations
    x = zeros(Float64, n)
    y = Float64.(generation)

    for gen in 0:maximum(generation)
        gen_idx = findall(generation .== gen)
        n_gen = length(gen_idx)
        for (i, idx) in enumerate(gen_idx)
            x[idx] = (i - 0.5) / max(n_gen, 1) * n_gen
        end
    end

    # Edges
    edges = Tuple{Int, Int}[]
    for i in 1:n
        if !isnothing(ped.sire[i]) && haskey(id_to_idx, ped.sire[i])
            push!(edges, (id_to_idx[ped.sire[i]], i))
        end
        if !isnothing(ped.dam[i]) && haskey(id_to_idx, ped.dam[i])
            push!(edges, (id_to_idx[ped.dam[i]], i))
        end
    end

    return (
        x = x,
        y = y,
        ids = ped.id,
        edges = edges,
        generation = generation
    )
end

# =============================================================================
# Genomic Prediction Visualization Data
# =============================================================================

"""
    prediction_scatter_data(observed::AbstractVector, predicted::AbstractVector) -> NamedTuple

Prepare data for observed vs. predicted scatter plot.
"""
function prediction_scatter_data(observed::AbstractVector{T},
                                 predicted::AbstractVector{T}) where T<:Real

    # Remove missing values
    valid = .!isnan.(observed) .& .!isnan.(predicted)
    obs_v = observed[valid]
    pred_v = predicted[valid]

    # Correlation
    r = cor(obs_v, pred_v)

    # Regression line
    slope, intercept = simple_regression(pred_v, obs_v)

    # Range for regression line
    pred_range = [minimum(pred_v), maximum(pred_v)]
    line_y = intercept .+ slope .* pred_range

    # 1:1 line
    all_vals = vcat(obs_v, pred_v)
    identity_range = [minimum(all_vals), maximum(all_vals)]

    return (
        observed = obs_v,
        predicted = pred_v,
        correlation = r,
        regression_slope = slope,
        regression_intercept = intercept,
        regression_x = pred_range,
        regression_y = line_y,
        identity_range = identity_range
    )
end

"""
    manhattan_plot_data(positions::AbstractVector, pvalues::AbstractVector;
                        chromosome::AbstractVector=Int[],
                        significance::Real=5e-8) -> NamedTuple

Prepare data for Manhattan plot.

# Arguments
- `positions`: Marker positions
- `pvalues`: P-values (will be -log10 transformed)
- `chromosome`: Chromosome assignments
- `significance`: Genome-wide significance threshold
"""
function manhattan_plot_data(positions::AbstractVector,
                             pvalues::AbstractVector{T};
                             chromosome::AbstractVector=Int[],
                             significance::Real=5e-8) where T<:Real

    n = length(positions)

    if isempty(chromosome)
        chromosome = ones(Int, n)
    end

    # -log10 p-values
    log_p = -log10.(pvalues)

    # Handle Inf from p=0
    max_finite = maximum(log_p[isfinite.(log_p)])
    log_p[.!isfinite.(log_p)] .= max_finite * 1.1

    # Cumulative position for multi-chromosome
    unique_chr = sort(unique(chromosome))
    cumulative_pos = zeros(Float64, n)

    offset = 0.0
    chr_centers = Float64[]
    chr_labels = String[]

    for chr in unique_chr
        chr_idx = findall(chromosome .== chr)
        chr_pos = positions[chr_idx]

        cumulative_pos[chr_idx] = chr_pos .+ offset
        push!(chr_centers, offset + (minimum(chr_pos) + maximum(chr_pos)) / 2)
        push!(chr_labels, string(chr))

        offset += maximum(chr_pos) - minimum(chr_pos) + maximum(chr_pos) * 0.1
    end

    # Significant markers
    sig_threshold = -log10(significance)
    is_significant = log_p .>= sig_threshold

    return (
        x = cumulative_pos,
        y = log_p,
        chromosome = chromosome,
        is_significant = is_significant,
        significance_line = sig_threshold,
        chr_centers = chr_centers,
        chr_labels = chr_labels
    )
end

"""
    qq_plot_data(observed_p::AbstractVector) -> NamedTuple

Prepare data for QQ plot of p-values.
"""
function qq_plot_data(observed_p::AbstractVector{T}) where T<:Real
    # Remove NaN and sort
    p_valid = filter(!isnan, observed_p)
    n = length(p_valid)

    # Sort observed p-values
    sorted_p = sort(p_valid)
    observed = -log10.(sorted_p)

    # Expected under null
    expected = -log10.((1:n) ./ (n + 1))

    # Confidence band (approximate)
    alpha = 0.05
    lower = -log10.(quantile.(Distributions_Beta.(1:n, n:-1:1 .+ 1), 1 - alpha/2))
    upper = -log10.(quantile.(Distributions_Beta.(1:n, n:-1:1 .+ 1), alpha/2))

    # Simplified confidence band
    se = sqrt.((1:n) .* (n .+ 1 .- (1:n)) ./ ((n + 1)^2 * (n + 2)))
    z = 1.96
    lower_simple = expected .- z .* se ./ log(10)
    upper_simple = expected .+ z .* se ./ log(10)

    # Genomic inflation factor
    lambda_gc = median(observed) / median(expected)

    return (
        expected = expected,
        observed = observed,
        identity_line = [0.0, maximum(expected)],
        ci_lower = max.(0, lower_simple),
        ci_upper = upper_simple,
        lambda_gc = lambda_gc
    )
end

# Simplified Beta distribution quantile (placeholder)
function Distributions_Beta(a, b)
    return (shape_a=a, shape_b=b)
end

function quantile(d::NamedTuple, p::Real)
    # Simplified approximation for beta quantile
    a, b = d.shape_a, d.shape_b
    return a / (a + b)  # Mean as approximation
end

# =============================================================================
# Breeding Value Visualization Data
# =============================================================================

"""
    ebv_rank_plot_data(ids::AbstractVector, ebv::AbstractVector;
                       n_top::Int=20) -> NamedTuple

Prepare data for ranking plot of estimated breeding values.
"""
function ebv_rank_plot_data(ids::AbstractVector, ebv::AbstractVector{T};
                            n_top::Int=20) where T<:Real

    # Sort by EBV
    order = sortperm(ebv, rev=true)

    top_idx = order[1:min(n_top, length(order))]
    bottom_idx = order[max(1, end-n_top+1):end]

    return (
        all_ids = ids[order],
        all_ebv = ebv[order],
        top_ids = ids[top_idx],
        top_ebv = ebv[top_idx],
        top_ranks = 1:length(top_idx),
        bottom_ids = ids[bottom_idx],
        bottom_ebv = ebv[bottom_idx],
        mean_ebv = mean(ebv),
        sd_ebv = std(ebv)
    )
end

"""
    genetic_trend_data(generation::AbstractVector, ebv::AbstractVector) -> NamedTuple

Prepare data for genetic trend plot across generations.
"""
function genetic_trend_data(generation::AbstractVector,
                            ebv::AbstractVector{T}) where T<:Real

    unique_gen = sort(unique(generation))

    mean_ebv = [mean(ebv[generation .== g]) for g in unique_gen]
    sd_ebv = [std(ebv[generation .== g]) for g in unique_gen]
    n_per_gen = [sum(generation .== g) for g in unique_gen]

    # Standard error
    se_ebv = sd_ebv ./ sqrt.(n_per_gen)

    # Confidence bands
    ci_lower = mean_ebv .- 1.96 .* se_ebv
    ci_upper = mean_ebv .+ 1.96 .* se_ebv

    # Genetic gain per generation
    if length(unique_gen) > 1
        genetic_gain = mean(diff(mean_ebv))
    else
        genetic_gain = 0.0
    end

    return (
        generation = unique_gen,
        mean_ebv = mean_ebv,
        sd_ebv = sd_ebv,
        se_ebv = se_ebv,
        ci_lower = ci_lower,
        ci_upper = ci_upper,
        n_per_gen = n_per_gen,
        genetic_gain = genetic_gain
    )
end

# =============================================================================
# Variance Component Visualization Data
# =============================================================================

"""
    variance_partition_data(variance_components::Vector{T},
                            component_names::Vector{String}) -> NamedTuple

Prepare data for variance partition pie/bar chart.
"""
function variance_partition_data(variance_components::Vector{T},
                                 component_names::Vector{String}) where T<:Real

    total = sum(variance_components)
    proportions = variance_components ./ total

    # For pie chart: compute angles
    angles = proportions .* 360
    cumulative_angles = cumsum(angles)
    start_angles = [0; cumulative_angles[1:end-1]]

    return (
        components = variance_components,
        names = component_names,
        proportions = proportions,
        percentages = proportions .* 100,
        total = total,
        start_angles = start_angles,
        end_angles = cumulative_angles
    )
end

"""
    heritability_posterior_data(h2_samples::AbstractVector; n_bins::Int=30) -> NamedTuple

Prepare data for heritability posterior distribution plot.
"""
function heritability_posterior_data(h2_samples::AbstractVector{T};
                                     n_bins::Int=30) where T<:Real

    # Density
    density_data = density_plot_data(h2_samples; n_bins=n_bins)

    # Prior (often uniform on [0,1])
    prior_x = range(0, 1, length=100)
    prior_y = ones(100)  # Uniform

    # Probability statements
    prob_gt_05 = mean(h2_samples .> 0.5)
    prob_gt_03 = mean(h2_samples .> 0.3)
    prob_lt_01 = mean(h2_samples .< 0.1)

    return (
        x = density_data.x,
        density = density_data.density,
        mean = density_data.mean,
        median = density_data.median,
        hpd_lower = density_data.hpd_lower,
        hpd_upper = density_data.hpd_upper,
        prior_x = collect(prior_x),
        prior_y = prior_y,
        prob_gt_05 = prob_gt_05,
        prob_gt_03 = prob_gt_03,
        prob_lt_01 = prob_lt_01
    )
end

# =============================================================================
# Helper Functions
# =============================================================================

"""
Simple linear regression for plotting.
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
# Pedigree Type Definition (placeholder)
# =============================================================================

if !@isdefined(Pedigree)
    struct Pedigree
        id::Vector{String}
        sire::Vector{Union{String, Nothing}}
        dam::Vector{Union{String, Nothing}}
    end
end

