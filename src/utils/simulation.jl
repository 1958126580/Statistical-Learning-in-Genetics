# =============================================================================
# simulation.jl - Simulation Utilities for Statistical Genetics
# =============================================================================
#
# Functions for simulating genetic data for testing, teaching, and
# methods development. Includes phenotype, genotype, and pedigree simulation.
#
# Reference: Sorensen & Gianola (2002) Ch. 15
# =============================================================================

using LinearAlgebra
using Statistics
using Random

# =============================================================================
# Phenotype Simulation
# =============================================================================

"""
    simulate_phenotypes(n::Int; h²::Real=0.3, n_qtl::Int=100,
                        distribution::Symbol=:normal,
                        seed::Int=42) -> NamedTuple

Simulate phenotypic values with known genetic architecture.

# Arguments
- `n`: Number of individuals
- `h²`: Heritability (σ²_a / σ²_p)
- `n_qtl`: Number of QTL affecting the trait
- `distribution`: QTL effect distribution (:normal, :gamma, :exponential)
- `seed`: Random seed

# Returns
Named tuple with:
- `y`: Phenotypic values
- `g`: True genetic values
- `e`: Environmental effects
- `qtl_effects`: True QTL effects

# Model
y = μ + g + e
where g ~ N(0, σ²_a) and e ~ N(0, σ²_e)
with h² = σ²_a / (σ²_a + σ²_e)

# Example
```julia
data = simulate_phenotypes(1000, h²=0.5, n_qtl=50)
println("True h²: 0.5")
println("Realized h²: ", var(data.g) / var(data.y))
```
"""
function simulate_phenotypes(n::Int; h²::Real=0.3, n_qtl::Int=100,
                             μ::Real=100.0, σ²_p::Real=100.0,
                             distribution::Symbol=:normal,
                             seed::Int=42)

    Random.seed!(seed)

    # Variance components
    σ²_a = h² * σ²_p
    σ²_e = (1 - h²) * σ²_p

    # Simulate genotypes at QTL (0, 1, 2)
    maf = rand(n_qtl) .* 0.4 .+ 0.05  # MAF between 0.05 and 0.45
    genotypes = zeros(n, n_qtl)
    for j in 1:n_qtl
        p = maf[j]
        for i in 1:n
            genotypes[i, j] = sum(rand(2) .< p)
        end
    end

    # Center genotypes
    genotypes_centered = genotypes .- 2 .* maf'

    # QTL effects
    qtl_effects = if distribution == :normal
        randn(n_qtl)
    elseif distribution == :gamma
        # Heavy-tailed: few large effects
        rand_gamma(0.4, 1.0, n_qtl) .* (2 .* (rand(n_qtl) .> 0.5) .- 1)
    elseif distribution == :exponential
        -log.(rand(n_qtl)) .* (2 .* (rand(n_qtl) .> 0.5) .- 1)
    else
        randn(n_qtl)
    end

    # Scale effects to achieve target genetic variance
    g_raw = genotypes_centered * qtl_effects
    g = g_raw .* sqrt(σ²_a / var(g_raw))

    # Environmental effects
    e = randn(n) .* sqrt(σ²_e)

    # Phenotypes
    y = μ .+ g .+ e

    return (
        y = y,
        g = g,
        e = e,
        genotypes = genotypes,
        qtl_effects = qtl_effects .* sqrt(σ²_a / var(g_raw)),
        maf = maf,
        μ = μ,
        true_h² = h²,
        realized_h² = var(g) / var(y)
    )
end

"""
    simulate_correlated_traits(n::Int, n_traits::Int;
                               h²::Vector{<:Real}=[0.3, 0.3],
                               r_g::Real=0.5, r_e::Real=0.3,
                               seed::Int=42) -> NamedTuple

Simulate correlated phenotypic traits.

# Arguments
- `n`: Number of individuals
- `n_traits`: Number of traits
- `h²`: Heritability for each trait
- `r_g`: Genetic correlation between traits
- `r_e`: Environmental correlation between traits

# Returns
Named tuple with phenotype matrix and genetic/environmental components.
"""
function simulate_correlated_traits(n::Int, n_traits::Int=2;
                                    h²::Vector{<:Real}=[0.3, 0.3],
                                    r_g::Real=0.5, r_e::Real=0.3,
                                    σ²_p::Vector{<:Real}=[100.0, 100.0],
                                    seed::Int=42)

    Random.seed!(seed)

    if length(h²) != n_traits
        h² = fill(h²[1], n_traits)
    end
    if length(σ²_p) != n_traits
        σ²_p = fill(σ²_p[1], n_traits)
    end

    # Genetic variance-covariance matrix
    σ²_a = h² .* σ²_p
    G = diagm(sqrt.(σ²_a)) * [i == j ? 1.0 : r_g for i in 1:n_traits, j in 1:n_traits] *
        diagm(sqrt.(σ²_a))

    # Environmental variance-covariance matrix
    σ²_e = (1 .- h²) .* σ²_p
    E = diagm(sqrt.(σ²_e)) * [i == j ? 1.0 : r_e for i in 1:n_traits, j in 1:n_traits] *
        diagm(sqrt.(σ²_e))

    # Simulate genetic effects (multivariate normal)
    L_G = cholesky(G + 1e-8 * I(n_traits)).L
    g = Matrix{Float64}(undef, n, n_traits)
    for i in 1:n
        g[i, :] = L_G * randn(n_traits)
    end

    # Simulate environmental effects
    L_E = cholesky(E + 1e-8 * I(n_traits)).L
    e = Matrix{Float64}(undef, n, n_traits)
    for i in 1:n
        e[i, :] = L_E * randn(n_traits)
    end

    # Phenotypes
    y = g .+ e

    return (
        y = y,
        g = g,
        e = e,
        G_cov = G,
        E_cov = E,
        h² = h²,
        r_g = r_g,
        r_e = r_e
    )
end

# =============================================================================
# Genotype Simulation
# =============================================================================

"""
    simulate_genotypes(n::Int, p::Int;
                       maf_min::Real=0.01, maf_max::Real=0.5,
                       ld::Real=0.0, seed::Int=42) -> GenotypeData

Simulate genotype data.

# Arguments
- `n`: Number of individuals
- `p`: Number of markers
- `maf_min`, `maf_max`: MAF range
- `ld`: Linkage disequilibrium strength (0 = no LD)
- `seed`: Random seed

# Returns
GenotypeData object with genotype matrix.

# Example
```julia
geno = simulate_genotypes(500, 10000, maf_min=0.05)
println("Simulated ", size(geno.genotypes)...)
```
"""
function simulate_genotypes(n::Int, p::Int;
                            maf_min::Real=0.01, maf_max::Real=0.5,
                            ld::Real=0.0, seed::Int=42)

    Random.seed!(seed)

    # Minor allele frequencies
    maf = rand(p) .* (maf_max - maf_min) .+ maf_min

    genotypes = zeros(Int, n, p)

    if ld ≈ 0
        # Independent markers
        for j in 1:p
            p_j = maf[j]
            for i in 1:n
                genotypes[i, j] = sum(rand(2) .< p_j)
            end
        end
    else
        # Simulate with LD (AR(1) process on latent)
        latent = Matrix{Float64}(undef, n, p)

        for i in 1:n
            latent[i, 1] = randn()
            for j in 2:p
                latent[i, j] = ld * latent[i, j-1] + sqrt(1 - ld^2) * randn()
            end
        end

        # Convert to genotypes based on MAF
        for j in 1:p
            # Threshold to get correct MAF
            threshold = quantile_normal(1 - maf[j])
            for i in 1:n
                # Each allele
                g1 = latent[i, j] > threshold ? 1 : 0
                g2 = (ld * latent[i, j] + sqrt(1 - ld^2) * randn()) > threshold ? 1 : 0
                genotypes[i, j] = g1 + g2
            end
        end
    end

    ids = ["IND$i" for i in 1:n]
    marker_names = ["M$j" for j in 1:p]

    return GenotypeData(Float64.(genotypes), ids, marker_names)
end

"""
    simulate_genotypes_from_pedigree(ped::Pedigree, n_markers::Int;
                                     maf_min::Real=0.05, maf_max::Real=0.5,
                                     seed::Int=42) -> GenotypeData

Simulate genotypes following pedigree structure.

Genotypes are inherited according to Mendelian rules.

# Arguments
- `ped`: Pedigree object
- `n_markers`: Number of markers to simulate
- `maf_min`, `maf_max`: MAF range for founder alleles

# Returns
GenotypeData with genotypes consistent with pedigree.
"""
function simulate_genotypes_from_pedigree(ped, n_markers::Int;
                                          maf_min::Real=0.05, maf_max::Real=0.5,
                                          seed::Int=42)

    Random.seed!(seed)

    n = length(ped.id)
    id_to_idx = Dict(id => i for (i, id) in enumerate(ped.id))

    # Order pedigree (parents before offspring)
    order = topological_sort_pedigree(ped)

    # Founder allele frequencies
    maf = rand(n_markers) .* (maf_max - maf_min) .+ maf_min

    # Store haplotypes (2 per individual)
    hap1 = zeros(Int, n, n_markers)
    hap2 = zeros(Int, n, n_markers)

    for idx in order
        sire_id = ped.sire[idx]
        dam_id = ped.dam[idx]

        for j in 1:n_markers
            if isnothing(sire_id) || !haskey(id_to_idx, sire_id)
                # Founder: sample from population
                hap1[idx, j] = rand() < maf[j] ? 1 : 0
            else
                # Non-founder: inherit from sire
                sire_idx = id_to_idx[sire_id]
                hap1[idx, j] = rand() < 0.5 ? hap1[sire_idx, j] : hap2[sire_idx, j]
            end

            if isnothing(dam_id) || !haskey(id_to_idx, dam_id)
                hap2[idx, j] = rand() < maf[j] ? 1 : 0
            else
                dam_idx = id_to_idx[dam_id]
                hap2[idx, j] = rand() < 0.5 ? hap1[dam_idx, j] : hap2[dam_idx, j]
            end
        end
    end

    genotypes = Float64.(hap1 .+ hap2)
    marker_names = ["M$j" for j in 1:n_markers]

    return GenotypeData(genotypes, ped.id, marker_names)
end

# =============================================================================
# Pedigree Simulation
# =============================================================================

"""
    simulate_pedigree(n_founders::Int, n_generations::Int;
                      offspring_per_mating::Int=4,
                      n_matings_per_gen::Int=10,
                      seed::Int=42) -> Pedigree

Simulate a multi-generation pedigree.

# Arguments
- `n_founders`: Number of founder animals (half male, half female)
- `n_generations`: Number of generations to simulate
- `offspring_per_mating`: Average offspring per mating
- `n_matings_per_gen`: Number of matings per generation
- `seed`: Random seed

# Returns
Pedigree object with simulated pedigree.

# Example
```julia
ped = simulate_pedigree(20, 5, offspring_per_mating=3)
println("Simulated pedigree with ", length(ped.id), " animals")
```
"""
function simulate_pedigree(n_founders::Int, n_generations::Int;
                           offspring_per_mating::Int=4,
                           n_matings_per_gen::Int=10,
                           seed::Int=42)

    Random.seed!(seed)

    ids = String[]
    sires = Union{String, Nothing}[]
    dams = Union{String, Nothing}[]

    # Founders
    n_males = n_founders ÷ 2
    n_females = n_founders - n_males

    males = String[]
    females = String[]

    for i in 1:n_males
        id = "F$(i)M"
        push!(ids, id)
        push!(sires, nothing)
        push!(dams, nothing)
        push!(males, id)
    end

    for i in 1:n_females
        id = "F$(i)F"
        push!(ids, id)
        push!(sires, nothing)
        push!(dams, nothing)
        push!(females, id)
    end

    # Generate offspring
    animal_counter = n_founders

    for gen in 1:n_generations
        new_males = String[]
        new_females = String[]

        for _ in 1:n_matings_per_gen
            if isempty(males) || isempty(females)
                break
            end

            # Random mating
            sire = rand(males)
            dam = rand(females)

            # Produce offspring
            n_offspring = max(1, offspring_per_mating + rand(-1:1))

            for _ in 1:n_offspring
                animal_counter += 1
                is_male = rand() < 0.5

                id = "G$(gen)A$(animal_counter)" * (is_male ? "M" : "F")
                push!(ids, id)
                push!(sires, sire)
                push!(dams, dam)

                if is_male
                    push!(new_males, id)
                else
                    push!(new_females, id)
                end
            end
        end

        # Update breeding pool (could add selection here)
        males = vcat(males[end-min(5, length(males)-1):end], new_males)
        females = vcat(females[end-min(5, length(females)-1):end], new_females)
    end

    return Pedigree(ids, sires, dams)
end

"""
    simulate_half_sib_design(n_sires::Int, n_offspring_per_sire::Int;
                             seed::Int=42) -> Pedigree

Simulate a half-sib design (common in sire model analysis).

# Arguments
- `n_sires`: Number of sires
- `n_offspring_per_sire`: Number of offspring per sire

# Returns
Pedigree with half-sib family structure.
"""
function simulate_half_sib_design(n_sires::Int, n_offspring_per_sire::Int;
                                  seed::Int=42)

    Random.seed!(seed)

    n_total = n_sires + n_sires * n_offspring_per_sire

    ids = String[]
    sires = Union{String, Nothing}[]
    dams = Union{String, Nothing}[]

    # Sires (founders)
    for s in 1:n_sires
        id = "Sire$s"
        push!(ids, id)
        push!(sires, nothing)
        push!(dams, nothing)
    end

    # Offspring (each with unique dam)
    dam_counter = 0
    for s in 1:n_sires
        sire_id = "Sire$s"

        for o in 1:n_offspring_per_sire
            dam_counter += 1
            offspring_id = "Offspring_S$(s)_O$(o)"

            push!(ids, offspring_id)
            push!(sires, sire_id)
            push!(dams, "Dam$dam_counter")  # Unknown dam
        end
    end

    return Pedigree(ids, sires, dams)
end

# =============================================================================
# Mixed Model Data Simulation
# =============================================================================

"""
    simulate_mixed_model_data(n::Int, n_fixed::Int, n_random::Int;
                              σ²_u::Real=1.0, σ²_e::Real=1.0,
                              seed::Int=42) -> NamedTuple

Simulate data for a linear mixed model.

Model: y = Xβ + Zu + e

# Arguments
- `n`: Number of observations
- `n_fixed`: Number of fixed effect levels (including intercept)
- `n_random`: Number of random effect levels

# Returns
Named tuple with y, X, Z, β, u, and variance components.
"""
function simulate_mixed_model_data(n::Int, n_fixed::Int, n_random::Int;
                                   σ²_u::Real=1.0, σ²_e::Real=1.0,
                                   seed::Int=42)

    Random.seed!(seed)

    # Fixed effects design matrix
    X = [ones(n) randn(n, n_fixed - 1)]

    # Random effects design matrix (incidence matrix)
    Z = zeros(n, n_random)
    for i in 1:n
        Z[i, rand(1:n_random)] = 1.0
    end

    # True parameters
    β = randn(n_fixed)
    u = randn(n_random) .* sqrt(σ²_u)
    e = randn(n) .* sqrt(σ²_e)

    # Response
    y = X * β + Z * u + e

    return (
        y = y,
        X = X,
        Z = Z,
        β = β,
        u = u,
        e = e,
        σ²_u = σ²_u,
        σ²_e = σ²_e,
        λ = σ²_e / σ²_u
    )
end

"""
    simulate_animal_model_data(ped::Pedigree;
                               h²::Real=0.3, σ²_p::Real=100.0,
                               fixed_effects::Matrix{<:Real}=ones(0, 0),
                               seed::Int=42) -> NamedTuple

Simulate data for an animal model following pedigree structure.

Model: y = Xβ + Za + e
where a ~ N(0, Aσ²_a) and A is the numerator relationship matrix.

# Arguments
- `ped`: Pedigree object
- `h²`: Heritability
- `σ²_p`: Phenotypic variance
- `fixed_effects`: Optional fixed effects (e.g., sex, herd)

# Returns
Named tuple with phenotypes and model components.
"""
function simulate_animal_model_data(ped;
                                    h²::Real=0.3, σ²_p::Real=100.0,
                                    fixed_effects::AbstractMatrix=ones(0, 0),
                                    seed::Int=42)

    Random.seed!(seed)

    n = length(ped.id)

    # Variance components
    σ²_a = h² * σ²_p
    σ²_e = (1 - h²) * σ²_p

    # Compute relationship matrix
    A = compute_A_matrix(ped)

    # Sample breeding values from MVN(0, Aσ²_a)
    L_A = cholesky(A + 1e-8 * I(n)).L
    a = L_A * randn(n) .* sqrt(σ²_a)

    # Environmental effects
    e = randn(n) .* sqrt(σ²_e)

    # Fixed effects
    if size(fixed_effects, 1) == n
        X = [ones(n) fixed_effects]
        β = randn(size(X, 2))
        fixed_part = X * β
    else
        X = ones(n, 1)
        β = [100.0]  # Mean
        fixed_part = X * β
    end

    # Response
    y = fixed_part .+ a .+ e

    # Design matrices for MME
    Z = Matrix{Float64}(I(n))

    return (
        y = y,
        X = X,
        Z = Z,
        A = A,
        β = β,
        a = a,
        e = e,
        σ²_a = σ²_a,
        σ²_e = σ²_e,
        h² = h²,
        ids = ped.id
    )
end

# =============================================================================
# Genomic Prediction Data Simulation
# =============================================================================

"""
    simulate_genomic_prediction_data(n_train::Int, n_test::Int, n_markers::Int;
                                     n_qtl::Int=100, h²::Real=0.5,
                                     maf_min::Real=0.05, seed::Int=42) -> NamedTuple

Simulate data for genomic prediction with train/test split.

# Arguments
- `n_train`: Training set size
- `n_test`: Test set size
- `n_markers`: Number of markers
- `n_qtl`: Number of causal variants
- `h²`: Heritability
- `maf_min`: Minimum MAF

# Returns
Named tuple with training and test data, true QTL effects.
"""
function simulate_genomic_prediction_data(n_train::Int, n_test::Int, n_markers::Int;
                                          n_qtl::Int=100, h²::Real=0.5,
                                          maf_min::Real=0.05, seed::Int=42)

    Random.seed!(seed)

    n_total = n_train + n_test

    # Simulate genotypes
    maf = rand(n_markers) .* (0.5 - maf_min) .+ maf_min
    M = zeros(n_total, n_markers)

    for j in 1:n_markers
        p = maf[j]
        for i in 1:n_total
            M[i, j] = sum(rand(2) .< p)
        end
    end

    # Select QTL (subset of markers)
    qtl_idx = sort(sample(1:n_markers, min(n_qtl, n_markers), replace=false))

    # QTL effects (sparse)
    β_true = zeros(n_markers)
    β_true[qtl_idx] = randn(length(qtl_idx))

    # Genetic values
    M_centered = M .- 2 .* maf'
    g = M_centered * β_true

    # Scale to target heritability
    σ²_g = var(g)
    σ²_e = σ²_g * (1 - h²) / h²
    e = randn(n_total) .* sqrt(σ²_e)

    y = g .+ e

    # Split
    train_idx = 1:n_train
    test_idx = (n_train + 1):n_total

    return (
        y_train = y[train_idx],
        y_test = y[test_idx],
        M_train = M[train_idx, :],
        M_test = M[test_idx, :],
        g_train = g[train_idx],
        g_test = g[test_idx],
        β_true = β_true,
        qtl_idx = qtl_idx,
        maf = maf,
        h² = h²,
        true_accuracy = cor(g[test_idx], y[test_idx])
    )
end

# =============================================================================
# Helper Functions
# =============================================================================

"""
Compute numerator relationship matrix from pedigree.
"""
function compute_A_matrix(ped)
    n = length(ped.id)
    id_to_idx = Dict(id => i for (i, id) in enumerate(ped.id))

    A = zeros(n, n)

    # Process in order (parents before offspring)
    order = topological_sort_pedigree(ped)

    for idx in order
        A[idx, idx] = 1.0

        sire_id = ped.sire[idx]
        dam_id = ped.dam[idx]

        sire_idx = isnothing(sire_id) || !haskey(id_to_idx, sire_id) ?
                   nothing : id_to_idx[sire_id]
        dam_idx = isnothing(dam_id) || !haskey(id_to_idx, dam_id) ?
                  nothing : id_to_idx[dam_id]

        # Inbreeding coefficient
        if !isnothing(sire_idx) && !isnothing(dam_idx)
            A[idx, idx] = 1.0 + 0.5 * A[sire_idx, dam_idx]
        end

        # Relationships with ancestors
        for j in 1:(idx-1)
            rel = 0.0
            if !isnothing(sire_idx)
                rel += 0.5 * A[sire_idx, j]
            end
            if !isnothing(dam_idx)
                rel += 0.5 * A[dam_idx, j]
            end
            A[idx, j] = rel
            A[j, idx] = rel
        end
    end

    return A
end

"""
Topological sort of pedigree (parents before offspring).
"""
function topological_sort_pedigree(ped)
    n = length(ped.id)
    id_to_idx = Dict(id => i for (i, id) in enumerate(ped.id))

    in_degree = zeros(Int, n)
    children = [Int[] for _ in 1:n]

    for i in 1:n
        if !isnothing(ped.sire[i]) && haskey(id_to_idx, ped.sire[i])
            in_degree[i] += 1
            push!(children[id_to_idx[ped.sire[i]]], i)
        end
        if !isnothing(ped.dam[i]) && haskey(id_to_idx, ped.dam[i])
            in_degree[i] += 1
            push!(children[id_to_idx[ped.dam[i]]], i)
        end
    end

    order = Int[]
    queue = [i for i in 1:n if in_degree[i] == 0]

    while !isempty(queue)
        idx = popfirst!(queue)
        push!(order, idx)

        for child in children[idx]
            in_degree[child] -= 1
            if in_degree[child] == 0
                push!(queue, child)
            end
        end
    end

    return order
end

"""
Sample from Gamma distribution (simplified).
"""
function rand_gamma(shape::Real, scale::Real, n::Int=1)
    # Marsaglia and Tsang's method
    samples = Vector{Float64}(undef, n)

    for i in 1:n
        if shape < 1
            samples[i] = rand_gamma(shape + 1, scale, 1)[1] * rand()^(1/shape)
        else
            d = shape - 1/3
            c = 1/sqrt(9*d)

            while true
                x = randn()
                v = (1 + c*x)^3

                if v > 0
                    u = rand()
                    if u < 1 - 0.0331*(x^2)^2 ||
                       log(u) < 0.5*x^2 + d*(1 - v + log(v))
                        samples[i] = d * v * scale
                        break
                    end
                end
            end
        end
    end

    return samples
end

"""
Sample without replacement.
"""
function sample(population, n::Int; replace::Bool=false)
    if replace
        return [population[rand(1:length(population))] for _ in 1:n]
    else
        pool = collect(population)
        result = similar(pool, n)
        for i in 1:n
            idx = rand(1:length(pool))
            result[i] = pool[idx]
            deleteat!(pool, idx)
        end
        return result
    end
end

"""
Standard normal quantile function (approximation).
"""
function quantile_normal(p::Real)
    # Rational approximation
    if p <= 0
        return -Inf
    elseif p >= 1
        return Inf
    elseif p == 0.5
        return 0.0
    end

    if p > 0.5
        return -quantile_normal(1 - p)
    end

    t = sqrt(-2 * log(p))
    c0 = 2.515517
    c1 = 0.802853
    c2 = 0.010328
    d1 = 1.432788
    d2 = 0.189269
    d3 = 0.001308

    return -(t - (c0 + c1*t + c2*t^2) / (1 + d1*t + d2*t^2 + d3*t^3))
end

# =============================================================================
# Type Definitions (placeholders)
# =============================================================================

if !@isdefined(Pedigree)
    struct Pedigree
        id::Vector{String}
        sire::Vector{Union{String, Nothing}}
        dam::Vector{Union{String, Nothing}}
    end
end

if !@isdefined(GenotypeData)
    struct GenotypeData
        genotypes::Matrix{Float64}
        individual_ids::Vector{String}
        marker_names::Vector{String}
    end
end

