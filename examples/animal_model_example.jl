# =============================================================================
# Animal Model Example
# =============================================================================
#
# This script demonstrates the animal model (individual model) for
# genetic evaluation, following methods from Sorensen & Gianola (2002).
#
# Topics covered:
# 1. Pedigree structure and relationship matrices
# 2. BLUP for breeding value estimation
# 3. Variance component estimation with REML
# 4. Bayesian inference for genetic parameters
# 5. Accuracy and reliability of EBVs
#
# =============================================================================

# For development, include source files directly
include("../src/core/types.jl")
include("../src/core/probability.jl")
include("../src/core/matrix_utils.jl")
include("../src/mixed_models/blup.jl")
include("../src/mixed_models/henderson.jl")
include("../src/quantitative_genetics/relationship.jl")
include("../src/variance_components/reml.jl")
include("../src/variance_components/bayesian_vc.jl")
include("../src/utils/simulation.jl")

using Statistics
using LinearAlgebra
using Random
using Printf

# =============================================================================
# 1. Simulate Pedigree and Data
# =============================================================================

println("=" ^ 60)
println("ANIMAL MODEL EXAMPLE")
println("=" ^ 60)
println()

Random.seed!(42)

# Simulate a multi-generation pedigree
println("Simulating pedigree structure...")
ped = simulate_pedigree(
    20,     # 20 founder animals
    4;      # 4 generations
    offspring_per_mating = 3,
    n_matings_per_gen = 8,
    seed = 42
)

n_animals = length(ped.id)
println("  Total animals: $n_animals")

# Count founders and non-founders
n_founders = sum(isnothing.(ped.sire) .& isnothing.(ped.dam))
println("  Founders: $n_founders")
println("  Non-founders: $(n_animals - n_founders)")
println()

# Compute numerator relationship matrix
println("Computing relationship matrix (A)...")
A = numerator_relationship_matrix(ped)

# Compute A-inverse (needed for MME)
A_inv = inverse_relationship_matrix(ped)

println("  A matrix dimension: $(size(A))")
println("  Mean inbreeding coefficient: $(round(mean(diag(A) .- 1), digits=4))")
println("  Max inbreeding coefficient: $(round(maximum(diag(A) .- 1), digits=4))")
println()

# =============================================================================
# 2. Simulate Phenotypes
# =============================================================================

println("Simulating phenotypic data...")

# True parameters
σ²_a = 40.0   # Additive genetic variance
σ²_e = 60.0   # Residual variance
h² = σ²_a / (σ²_a + σ²_e)  # 0.4

println("  True σ²_a: $σ²_a")
println("  True σ²_e: $σ²_e")
println("  True h²: $h²")

# Simulate breeding values from MVN(0, A*σ²_a)
L_A = cholesky(A + 1e-6 * I(n_animals)).L
a_true = L_A * randn(n_animals) * sqrt(σ²_a)

# Fixed effects: overall mean + sex effect
sex = rand(["M", "F"], n_animals)
sex_effect = [s == "M" ? 2.0 : 0.0 for s in sex]
μ = 100.0

# Design matrices
X = [ones(n_animals) [s == "M" ? 1.0 : 0.0 for s in sex]]
Z = Matrix{Float64}(I(n_animals))

# True fixed effects
β_true = [μ, 2.0]  # Mean and sex effect

# Residuals
e = randn(n_animals) * sqrt(σ²_e)

# Phenotypes
y = X * β_true + Z * a_true + e

println("  Phenotype mean: $(round(mean(y), digits=2))")
println("  Phenotype variance: $(round(var(y), digits=2))")
println()

# =============================================================================
# 3. BLUP Estimation (Known Variance Components)
# =============================================================================

println("-" ^ 60)
println("BLUP Estimation (Known Variance Components)")
println("-" ^ 60)

blup_result = blup(y, X, Z, A, σ²_a, σ²_e)

println("Fixed Effects (BLUE):")
println("  Intercept: $(round(blup_result.β[1], digits=2)) (true: $(β_true[1]))")
println("  Sex effect: $(round(blup_result.β[2], digits=2)) (true: $(β_true[2]))")
println()

# Compare estimated and true breeding values
ebv = blup_result.u
cor_ebv = cor(ebv, a_true)
println("Breeding Value Estimation:")
println("  Correlation with true BV: $(round(cor_ebv, digits=3))")
println("  Mean EBV: $(round(mean(ebv), digits=2))")
println("  Var(EBV): $(round(var(ebv), digits=2))")
println()

# Accuracy for individual animals
accuracy = blup_result.accuracy
println("  Mean accuracy: $(round(mean(accuracy), digits=3))")
println("  Min accuracy: $(round(minimum(accuracy), digits=3))")
println("  Max accuracy: $(round(maximum(accuracy), digits=3))")
println()

# =============================================================================
# 4. Henderson's Mixed Model Equations
# =============================================================================

println("-" ^ 60)
println("Henderson's Mixed Model Equations")
println("-" ^ 60)

λ = σ²_e / σ²_a
mme_result = henderson_mme(y, X, Z, A_inv, λ)

println("MME Coefficient Matrix:")
println("  Dimension: $(size(mme_result.C))")
println("  Condition number: $(round(cond(mme_result.C), digits=0))")

# Verify solutions match BLUP
@assert norm(mme_result.β - blup_result.β) < 0.01 "MME and BLUP solutions differ!"
println("  Solutions verified: MME = BLUP ✓")
println()

# =============================================================================
# 5. REML Variance Component Estimation
# =============================================================================

println("-" ^ 60)
println("REML Variance Component Estimation")
println("-" ^ 60)

reml_result = reml_animal_model(y, X, Z, A;
    max_iter = 100,
    tol = 1e-6,
    verbose = false
)

σ²_a_est = reml_result.variance_components[1]
σ²_e_est = reml_result.variance_components[2]
h²_est = σ²_a_est / (σ²_a_est + σ²_e_est)

println("REML Estimates:")
println("  σ²_a: $(round(σ²_a_est, digits=2)) (true: $σ²_a)")
println("  σ²_e: $(round(σ²_e_est, digits=2)) (true: $σ²_e)")
println("  h²: $(round(h²_est, digits=3)) (true: $h²)")
println("  Converged: $(reml_result.converged)")
println("  Iterations: $(reml_result.iterations)")
println("  Log-likelihood: $(round(reml_result.log_likelihood, digits=2))")
println()

# =============================================================================
# 6. Bayesian Variance Component Estimation
# =============================================================================

println("-" ^ 60)
println("Bayesian Variance Component Estimation")
println("-" ^ 60)

bayes_result = gibbs_animal_model(y, X, Z, A;
    prior_ν_a = 3.0,
    prior_S²_a = σ²_a,
    prior_ν_e = 3.0,
    prior_S²_e = σ²_e,
    niter = 10000,
    burnin = 2000,
    thin = 2
)

println("Bayesian Estimates (Posterior Means):")
println("  σ²_a: $(round(bayes_result.posterior_mean[1], digits=2)) (true: $σ²_a)")
println("  σ²_e: $(round(bayes_result.posterior_mean[2], digits=2)) (true: $σ²_e)")
println()

# Posterior heritability
h²_posterior = posterior_heritability(bayes_result)
println("Posterior Heritability:")
println("  Mean: $(round(h²_posterior.mean, digits=3))")
println("  SD: $(round(h²_posterior.sd, digits=3))")
println("  95% HPD: [$(round(h²_posterior.hpd_lower, digits=3)), $(round(h²_posterior.hpd_upper, digits=3))]")
println("  P(h² > 0.3): $(round(h²_posterior.prob_h2_gt_03, digits=3))")
println()

# MCMC diagnostics
ess_a = bayes_result.ess[1]
ess_e = bayes_result.ess[2]
println("MCMC Diagnostics:")
println("  ESS for σ²_a: $(round(ess_a, digits=0))")
println("  ESS for σ²_e: $(round(ess_e, digits=0))")
println()

# =============================================================================
# 7. Top Animals by EBV
# =============================================================================

println("-" ^ 60)
println("Genetic Selection - Top 10 Animals by EBV")
println("-" ^ 60)

# Rank animals
rank_order = sortperm(ebv, rev=true)
top_10 = rank_order[1:10]

@printf("%-10s %10s %10s %10s %10s\n", "Animal", "EBV", "True BV", "Accuracy", "Rank")
@printf("%-10s %10s %10s %10s %10s\n", "-"^10, "-"^10, "-"^10, "-"^10, "-"^10)

for (i, idx) in enumerate(top_10)
    @printf("%-10s %10.2f %10.2f %10.3f %10d\n",
            ped.id[idx], ebv[idx], a_true[idx], accuracy[idx], i)
end
println()

# Selection differential
selection_intensity = 10  # Select top 10
selected_ebv = mean(ebv[top_10])
selected_true = mean(a_true[top_10])
selection_response = selected_true - mean(a_true)

println("Selection Analysis (Top 10):")
println("  Mean EBV of selected: $(round(selected_ebv, digits=2))")
println("  Mean true BV of selected: $(round(selected_true, digits=2))")
println("  Expected selection response: $(round(selection_response, digits=2))")
println()

# =============================================================================
# Summary
# =============================================================================

println("=" ^ 60)
println("SUMMARY")
println("=" ^ 60)
println()
@printf("%-25s %15s %15s\n", "Parameter", "Estimate", "True")
@printf("%-25s %15s %15s\n", "-"^25, "-"^15, "-"^15)
@printf("%-25s %15.2f %15.2f\n", "Genetic variance", σ²_a_est, σ²_a)
@printf("%-25s %15.2f %15.2f\n", "Residual variance", σ²_e_est, σ²_e)
@printf("%-25s %15.3f %15.3f\n", "Heritability", h²_est, h²)
@printf("%-25s %15.3f %15s\n", "EBV accuracy", cor_ebv, "-")
println()

println("Example complete!")

