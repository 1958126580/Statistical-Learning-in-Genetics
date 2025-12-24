# =============================================================================
# Genomic Prediction Example
# =============================================================================
#
# This script demonstrates genomic prediction methods from
# "Statistical Learning in Genetics" by Daniel Sorensen.
#
# Topics covered:
# 1. Simulating genomic data
# 2. GBLUP/RR-BLUP
# 3. Bayesian methods (BayesA, BayesB)
# 4. Cross-validation
# 5. Model comparison
#
# =============================================================================

# Load package (uncomment when package is installed)
# using StatisticalLearningGenetics

# For development, include source files directly
include("../src/core/types.jl")
include("../src/core/probability.jl")
include("../src/genomic_selection/gblup.jl")
include("../src/genomic_selection/bayesian_alphabet.jl")
include("../src/genomic_selection/cross_validation.jl")
include("../src/utils/simulation.jl")

using Statistics
using LinearAlgebra
using Random
using Printf

# =============================================================================
# 1. Data Simulation
# =============================================================================

println("=" ^ 60)
println("GENOMIC PREDICTION EXAMPLE")
println("=" ^ 60)
println()

Random.seed!(42)

# Simulation parameters
n_train = 500      # Training population size
n_test = 100       # Test population size
n_markers = 5000   # Number of SNP markers
n_qtl = 100        # Number of QTL (causal variants)
h² = 0.4           # Heritability

println("Simulating genomic data...")
println("  Training samples: $n_train")
println("  Test samples: $n_test")
println("  Markers: $n_markers")
println("  QTL: $n_qtl")
println("  True heritability: $h²")
println()

data = simulate_genomic_prediction_data(
    n_train, n_test, n_markers;
    n_qtl = n_qtl,
    h² = h²,
    seed = 42
)

println("Data simulation complete!")
println("  Phenotype variance: $(round(var(data.y_train), digits=2))")
println("  Genetic variance: $(round(var(data.g_train), digits=2))")
println()

# =============================================================================
# 2. GBLUP (Genomic BLUP)
# =============================================================================

println("-" ^ 60)
println("Method 1: GBLUP (Genomic BLUP)")
println("-" ^ 60)

# Fit GBLUP model
gblup_result = fit(GBLUP, data.y_train, data.M_train; verbose=false)

println("GBLUP Results:")
println("  Estimated σ²_g: $(round(gblup_result.σ²_g, digits=3))")
println("  Estimated σ²_e: $(round(gblup_result.σ²_e, digits=3))")
println("  Estimated h²: $(round(gblup_result.σ²_g / (gblup_result.σ²_g + gblup_result.σ²_e), digits=3))")

# Predict test set
gblup_pred = predict_gblup(data.y_train, data.M_train, data.M_test)
gblup_accuracy = cor(gblup_pred, data.y_test)
gblup_mse = mean((gblup_pred .- data.y_test).^2)

println("  Test set correlation: $(round(gblup_accuracy, digits=3))")
println("  Test set MSE: $(round(gblup_mse, digits=3))")
println()

# =============================================================================
# 3. RR-BLUP (Ridge Regression BLUP)
# =============================================================================

println("-" ^ 60)
println("Method 2: RR-BLUP (Ridge Regression BLUP)")
println("-" ^ 60)

rrblup_result = rrblup(data.y_train, data.M_train)

println("RR-BLUP Results:")
println("  Number of marker effects: $(length(rrblup_result.β))")
println("  Mean absolute effect: $(round(mean(abs.(rrblup_result.β)), digits=4))")
println("  Max absolute effect: $(round(maximum(abs.(rrblup_result.β)), digits=4))")

# Predict test set using marker effects
M_train_c = data.M_train .- mean(data.M_train, dims=1)
M_test_c = data.M_test .- mean(data.M_train, dims=1)
rrblup_pred = mean(data.y_train) .+ M_test_c * rrblup_result.β
rrblup_accuracy = cor(rrblup_pred, data.y_test)

println("  Test set correlation: $(round(rrblup_accuracy, digits=3))")
println()

# =============================================================================
# 4. Bayesian Methods
# =============================================================================

println("-" ^ 60)
println("Method 3: BayesA")
println("-" ^ 60)

# BayesA: marker-specific variances with scaled-inverse chi-squared prior
bayesa_result = fit(BayesA, data.y_train, data.M_train;
    niter = 5000,
    burnin = 1000,
    thin = 2
)

println("BayesA Results:")
println("  MCMC iterations: 5000 (burnin: 1000)")
println("  Posterior mean σ²_e: $(round(mean(bayesa_result.σ²_e_samples), digits=3))")

# Posterior mean of marker effects
β_bayesa = vec(mean(bayesa_result.β_samples, dims=1))
bayesa_pred = mean(data.y_train) .+ M_test_c * β_bayesa
bayesa_accuracy = cor(bayesa_pred, data.y_test)

println("  Test set correlation: $(round(bayesa_accuracy, digits=3))")

# Check ESS for convergence
ess_sigma = effective_sample_size(bayesa_result.σ²_e_samples)
println("  ESS for σ²_e: $(round(ess_sigma, digits=0))")
println()

# =============================================================================
# 5. Cross-Validation Comparison
# =============================================================================

println("-" ^ 60)
println("Cross-Validation Comparison (5-fold)")
println("-" ^ 60)

# GBLUP cross-validation
cv_gblup = kfold_cv(GBLUP, data.y_train, data.M_train; k=5, seed=42)

println("\nGBLUP Cross-Validation:")
println("  Overall correlation: $(round(cv_gblup.correlation, digits=3))")
println("  Overall MSE: $(round(cv_gblup.mse, digits=3))")
println("  Fold correlations: ", [round(r, digits=3) for r in cv_gblup.fold_correlations])
println("  Regression slope: $(round(cv_gblup.regression_slope, digits=3))")

# =============================================================================
# 6. Across-Population Prediction
# =============================================================================

println()
println("-" ^ 60)
println("Summary: Model Comparison")
println("-" ^ 60)
println()

@printf("%-15s %12s %12s\n", "Method", "Accuracy", "MSE")
@printf("%-15s %12s %12s\n", "-"^15, "-"^12, "-"^12)
@printf("%-15s %12.3f %12.3f\n", "GBLUP", gblup_accuracy, gblup_mse)
@printf("%-15s %12.3f %12s\n", "RR-BLUP", rrblup_accuracy, "-")
@printf("%-15s %12.3f %12s\n", "BayesA", bayesa_accuracy, "-")
println()

# =============================================================================
# 7. Theoretical Prediction Accuracy
# =============================================================================

println("-" ^ 60)
println("Theoretical Analysis")
println("-" ^ 60)

# Effective population size (assumed)
N_e = 100
L = 30  # Genome length in Morgans

# Effective number of chromosome segments
M_e = effective_chromosome_segments(N_e, L)
println("Effective chromosome segments (Mₑ): $(round(M_e, digits=0))")

# Expected accuracy
theory = prediction_accuracy_theory(h², n_train, n_markers, M_e)
println("Expected correlation: $(round(theory.expected_correlation, digits=3))")
println("Expected accuracy of GEBV: $(round(theory.expected_accuracy, digits=3))")
println()

# =============================================================================
# 8. QTL Detection (Effect Size Distribution)
# =============================================================================

println("-" ^ 60)
println("QTL Detection Analysis")
println("-" ^ 60)

# True QTL indices
true_qtl = data.qtl_idx

# Rank markers by absolute effect size
ranked_idx = sortperm(abs.(β_bayesa), rev=true)
top_100 = ranked_idx[1:100]

# How many true QTL are in top 100?
n_detected = length(intersect(top_100, true_qtl))
println("True QTL detected in top 100 markers: $n_detected / $(length(true_qtl))")

# Correlation of estimated effects with true effects at QTL
cor_effects = cor(β_bayesa[true_qtl], data.β_true[true_qtl])
println("Effect correlation at QTL: $(round(cor_effects, digits=3))")
println()

println("=" ^ 60)
println("Example complete!")
println("=" ^ 60)

