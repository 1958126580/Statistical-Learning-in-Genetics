# =============================================================================
# runtests.jl - Main Test Suite for StatisticalLearningGenetics
# =============================================================================
#
# Comprehensive test coverage for all modules implementing methods from
# "Statistical Learning in Genetics: An Introduction Using R"
#
# Run with: julia --project=. test/runtests.jl
# =============================================================================

using Test
using LinearAlgebra
using Statistics
using Random

# =============================================================================
# Test Dependencies
# =============================================================================

# For testing, we'll include the source files directly
# In production, use: using StatisticalLearningGenetics

# Include core modules
include("../src/core/constants.jl")
include("../src/core/types.jl")
include("../src/core/matrix_utils.jl")
include("../src/core/probability.jl")
include("../src/core/validation.jl")

# Include statistical modules
include("../src/bayesian/priors.jl")
include("../src/bayesian/posteriors.jl")
include("../src/bayesian/inference.jl")

include("../src/linear_models/ols.jl")
include("../src/linear_models/gls.jl")
include("../src/linear_models/ridge.jl")
include("../src/linear_models/lasso.jl")

include("../src/mixed_models/lmm.jl")
include("../src/mixed_models/blup.jl")
include("../src/mixed_models/henderson.jl")

include("../src/quantitative_genetics/relationship.jl")
include("../src/quantitative_genetics/heritability.jl")
include("../src/quantitative_genetics/breeding_value.jl")
include("../src/quantitative_genetics/genetic_variance.jl")

include("../src/variance_components/anova.jl")
include("../src/variance_components/reml.jl")
include("../src/variance_components/bayesian_vc.jl")

include("../src/genomic_selection/gblup.jl")
include("../src/genomic_selection/bayesian_alphabet.jl")
include("../src/genomic_selection/cross_validation.jl")

include("../src/mcmc/gibbs.jl")
include("../src/mcmc/metropolis_hastings.jl")
include("../src/mcmc/diagnostics.jl")

include("../src/utils/io.jl")
include("../src/utils/plotting.jl")
include("../src/utils/simulation.jl")

# =============================================================================
# Test Setup
# =============================================================================

Random.seed!(42)

# Create test data directory
test_data_dir = joinpath(@__DIR__, "test_data")
mkpath(test_data_dir)

# =============================================================================
# Core Module Tests
# =============================================================================

@testset "StatisticalLearningGenetics.jl" begin

    # =========================================================================
    # Constants Tests
    # =========================================================================
    @testset "Constants" begin
        @test MACHINE_EPSILON > 0
        @test MACHINE_EPSILON < 1e-10
        @test LOG_2PI ≈ log(2π)
        @test SQRT_2PI ≈ sqrt(2π)
    end

    # =========================================================================
    # Matrix Utilities Tests
    # =========================================================================
    @testset "Matrix Utilities" begin
        @testset "Positive Definiteness" begin
            # Positive definite matrix
            A = [4.0 2.0; 2.0 3.0]
            @test is_positive_definite(A)

            # Non-positive definite
            B = [1.0 2.0; 2.0 1.0]
            @test !is_positive_definite(B)

            # Make positive definite
            B_pd = make_positive_definite(B)
            @test is_positive_definite(B_pd)
        end

        @testset "Safe Cholesky" begin
            A = [4.0 2.0; 2.0 3.0]
            L = safe_cholesky(A)
            @test L * L' ≈ A

            # Nearly singular
            B = [1.0 0.999; 0.999 1.0]
            L_B = safe_cholesky(B)
            @test L_B * L_B' ≈ B atol=0.01
        end

        @testset "Kronecker Product" begin
            A = [1 2; 3 4]
            B = [5 6; 7 8]
            K = kronecker(A, B)
            @test size(K) == (4, 4)
            @test K[1, 1] == 5  # A[1,1] * B[1,1]
        end
    end

    # =========================================================================
    # Probability Distribution Tests
    # =========================================================================
    @testset "Probability Distributions" begin
        @testset "Normal Distribution" begin
            @test dnorm(0.0, 0.0, 1.0) ≈ 1/sqrt(2π)
            @test pnorm(0.0) ≈ 0.5
            @test qnorm(0.5) ≈ 0.0 atol=1e-6
            @test qnorm(0.975) ≈ 1.96 atol=0.01
        end

        @testset "Multivariate Normal" begin
            μ = [0.0, 0.0]
            Σ = [1.0 0.5; 0.5 1.0]
            x = [0.0, 0.0]
            @test dmvnorm(x, μ, Σ) > 0

            # Sample and check moments
            samples = [rmvnorm(μ, Σ) for _ in 1:10000]
            sample_mean = mean(samples)
            @test norm(sample_mean) < 0.1
        end

        @testset "Scaled Inverse Chi-Squared" begin
            ν = 5.0
            s² = 2.0
            samples = [rscaled_inv_chisq(ν, s²) for _ in 1:10000]
            @test all(samples .> 0)
            # Mean should be approximately s² for large ν
            @test mean(samples) ≈ s² atol=0.5
        end
    end

    # =========================================================================
    # Bayesian Prior Tests
    # =========================================================================
    @testset "Bayesian Priors" begin
        @testset "Normal Prior" begin
            prior = NormalPrior(0.0, 1.0)
            @test prior.μ == 0.0
            @test prior.σ² == 1.0
            @test log_pdf(prior, 0.0) ≈ -0.5 * log(2π)
        end

        @testset "Gamma Prior" begin
            prior = GammaPrior(2.0, 1.0)
            @test prior.shape == 2.0
            @test prior.rate == 1.0
            @test log_pdf(prior, 1.0) > -Inf
            @test log_pdf(prior, -1.0) == -Inf
        end

        @testset "Inverse Gamma Prior" begin
            prior = InverseGammaPrior(3.0, 2.0)
            @test log_pdf(prior, 1.0) > -Inf
            @test log_pdf(prior, 0.0) == -Inf
        end
    end

    # =========================================================================
    # Linear Models Tests
    # =========================================================================
    @testset "Linear Models" begin
        # Generate test data
        n, p = 100, 5
        X = [ones(n) randn(n, p-1)]
        β_true = [1.0, 2.0, -1.0, 0.5, 1.5]
        y = X * β_true + 0.5 * randn(n)

        @testset "OLS" begin
            result = fit(OrdinaryLeastSquares, X, y)
            @test length(result.β) == p
            @test norm(result.β - β_true) < 0.5
            @test result.r_squared > 0.9
            @test 0 < result.r_squared <= 1
        end

        @testset "Ridge Regression" begin
            result = fit(RidgeRegression, X, y; λ=0.1)
            @test length(result.β) == p
            # Ridge should shrink coefficients
            @test norm(result.β) <= norm(β_true) + 1.0
        end

        @testset "LASSO" begin
            result = fit(LassoRegression, X, y; λ=0.1)
            @test length(result.β) == p
        end
    end

    # =========================================================================
    # Mixed Model Tests
    # =========================================================================
    @testset "Mixed Models" begin
        # Generate test data for mixed model
        n = 100
        n_groups = 10
        X = [ones(n) randn(n)]
        Z = zeros(n, n_groups)
        for i in 1:n
            Z[i, ((i-1) % n_groups) + 1] = 1.0
        end

        β_true = [5.0, 2.0]
        u_true = randn(n_groups)
        σ²_u = 1.0
        σ²_e = 0.5
        y = X * β_true + Z * u_true + sqrt(σ²_e) * randn(n)

        @testset "BLUP" begin
            A = Matrix{Float64}(I(n_groups))  # Identity for simple model
            result = blup(y, X, Z, A, σ²_u, σ²_e)

            @test length(result.β) == 2
            @test length(result.u) == n_groups
            @test cor(result.u, u_true) > 0.5
        end

        @testset "Henderson's MME" begin
            A_inv = Matrix{Float64}(I(n_groups))
            λ = σ²_e / σ²_u
            result = henderson_mme(y, X, Z, A_inv, λ)

            @test size(result.C) == (2 + n_groups, 2 + n_groups)
            @test issymmetric(result.C)
        end
    end

    # =========================================================================
    # Quantitative Genetics Tests
    # =========================================================================
    @testset "Quantitative Genetics" begin
        @testset "Numerator Relationship Matrix" begin
            # Simple pedigree: 2 unrelated parents, 1 offspring
            ped = Pedigree(
                ["1", "2", "3"],
                [nothing, nothing, "1"],
                [nothing, nothing, "2"]
            )
            A = numerator_relationship_matrix(ped)

            @test size(A) == (3, 3)
            @test A[1, 1] == 1.0  # Self-relationship
            @test A[2, 2] == 1.0
            @test A[1, 2] == 0.0  # Unrelated
            @test A[3, 1] == 0.5  # Parent-offspring
            @test A[3, 2] == 0.5
            @test issymmetric(A)
        end

        @testset "Genomic Relationship Matrix" begin
            # Simulate genotypes
            n, p = 50, 1000
            M = rand(0:2, n, p)

            G = genomic_relationship_matrix(Float64.(M), method=:vanraden1)

            @test size(G) == (n, n)
            @test issymmetric(G)
            @test all(diag(G) .> 0)  # Diagonal should be positive
        end

        @testset "Heritability" begin
            σ²_a = 30.0
            σ²_e = 70.0

            h² = σ²_a / (σ²_a + σ²_e)
            @test h² ≈ 0.3
        end
    end

    # =========================================================================
    # Variance Component Tests
    # =========================================================================
    @testset "Variance Components" begin
        @testset "One-Way ANOVA" begin
            # Simulate data: 5 groups, 20 obs per group
            n_groups = 5
            n_per = 20
            σ²_between = 2.0
            σ²_within = 1.0

            groups = repeat(1:n_groups, inner=n_per)
            group_effects = randn(n_groups) * sqrt(σ²_between)
            y = group_effects[groups] + randn(n_groups * n_per) * sqrt(σ²_within)

            result = anova_oneway(y, groups)

            @test length(result.variance_components) == 2
            @test result.variance_components[2] > 0  # σ²_e
        end

        @testset "REML" begin
            n = 100
            q = 20
            X = ones(n, 1)
            Z = zeros(n, q)
            for i in 1:n
                Z[i, ((i-1) % q) + 1] = 1.0
            end

            σ²_u = 1.0
            σ²_e = 0.5
            u = randn(q) * sqrt(σ²_u)
            y = X * [5.0] + Z * u + randn(n) * sqrt(σ²_e)

            result = reml_lmm(y, X, Z; max_iter=50)

            @test length(result.variance_components) == 2
            @test result.converged || result.iterations == 50
        end
    end

    # =========================================================================
    # Genomic Selection Tests
    # =========================================================================
    @testset "Genomic Selection" begin
        # Simulate genomic data
        n = 100
        p = 500
        n_qtl = 20

        M = rand(0:2, n, p)
        M = Float64.(M)

        # QTL effects
        qtl_idx = sort(rand(1:p, n_qtl))
        β_true = zeros(p)
        β_true[qtl_idx] = randn(n_qtl)

        M_centered = M .- mean(M, dims=1)
        g = M_centered * β_true
        y = g + 0.5 * randn(n)

        @testset "GBLUP" begin
            result = fit(GBLUP, y, M; verbose=false)

            @test length(result.u) == n
            @test result.σ²_g > 0
            @test result.σ²_e > 0
        end

        @testset "RR-BLUP" begin
            result = rrblup(y, M)

            @test length(result.β) == p
            @test cor(result.β, β_true) > 0.3  # Should capture some signal
        end

        @testset "BayesA" begin
            result = fit(BayesA, y, M; niter=1000, burnin=200)

            @test size(result.β_samples, 2) == p
            @test result.σ²_e > 0
        end

        @testset "Cross-Validation" begin
            cv_result = kfold_cv(GBLUP, y, M; k=5)

            @test length(cv_result.predictions) == n
            @test !isnan(cv_result.correlation)
            @test -1 <= cv_result.correlation <= 1
        end
    end

    # =========================================================================
    # MCMC Diagnostics Tests
    # =========================================================================
    @testset "MCMC Diagnostics" begin
        # Generate correlated samples
        n = 1000
        samples = zeros(n)
        samples[1] = randn()
        for i in 2:n
            samples[i] = 0.9 * samples[i-1] + sqrt(1 - 0.81) * randn()
        end

        @testset "Effective Sample Size" begin
            ess = effective_sample_size(samples)

            @test ess > 0
            @test ess < n  # Should be less than n for correlated samples
        end

        @testset "Autocorrelation" begin
            acf = autocorrelation(samples, 50)

            @test length(acf) == 50
            @test acf[1] ≈ 0.9 atol=0.1  # Should be close to true AR(1) coefficient
        end

        @testset "Gelman-Rubin" begin
            # Two independent chains
            chain1 = randn(500)
            chain2 = randn(500) .+ 0.1  # Slightly different mean

            result = gelman_rubin([chain1, chain2])

            @test result.R_hat > 0
            @test result.R_hat < 2  # Should be reasonable
        end

        @testset "Geweke Test" begin
            result = geweke_test(samples)

            @test haskey(result, :z)
            @test haskey(result, :p_value)
            @test 0 <= result.p_value <= 1
        end
    end

    # =========================================================================
    # Simulation Tests
    # =========================================================================
    @testset "Simulation Utilities" begin
        @testset "Phenotype Simulation" begin
            data = simulate_phenotypes(200; h²=0.5, n_qtl=50, seed=123)

            @test length(data.y) == 200
            @test length(data.g) == 200
            @test var(data.g) / var(data.y) ≈ 0.5 atol=0.15
        end

        @testset "Genotype Simulation" begin
            geno = simulate_genotypes(100, 1000; seed=123)

            @test size(geno.genotypes) == (100, 1000)
            @test all(0 .<= geno.genotypes .<= 2)
        end

        @testset "Pedigree Simulation" begin
            ped = simulate_pedigree(10, 3; seed=123)

            @test length(ped.id) > 10  # Should have offspring
            @test length(ped.sire) == length(ped.id)
            @test length(ped.dam) == length(ped.id)
        end

        @testset "Mixed Model Data" begin
            data = simulate_mixed_model_data(100, 3, 10; seed=123)

            @test length(data.y) == 100
            @test size(data.X) == (100, 3)
            @test size(data.Z) == (100, 10)
        end
    end

    # =========================================================================
    # I/O Tests
    # =========================================================================
    @testset "I/O Utilities" begin
        @testset "Pedigree I/O" begin
            # Create test pedigree
            ped = Pedigree(
                ["1", "2", "3", "4"],
                [nothing, nothing, "1", "1"],
                [nothing, nothing, "2", "2"]
            )

            # Write and read
            test_file = joinpath(test_data_dir, "test_ped.csv")
            write_pedigree(test_file, ped)
            ped_read = read_pedigree(test_file)

            @test ped_read.id == ped.id
        end

        @testset "Genotype I/O" begin
            geno = simulate_genotypes(10, 100)

            test_file = joinpath(test_data_dir, "test_geno.txt")
            write_genotypes(test_file, geno)
            geno_read = read_genotypes(test_file; format=:matrix)

            @test size(geno_read.genotypes) == size(geno.genotypes)
        end
    end

    # =========================================================================
    # Integration Tests
    # =========================================================================
    @testset "Integration Tests" begin
        @testset "Full Genomic Prediction Pipeline" begin
            # Simulate complete dataset
            data = simulate_genomic_prediction_data(80, 20, 500;
                                                    n_qtl=30, h²=0.4, seed=42)

            # Fit GBLUP
            result = fit(GBLUP, data.y_train, data.M_train)

            # Predict test set
            pred = predict_gblup(data.y_train, data.M_train, data.M_test)

            # Check prediction accuracy
            accuracy = cor(pred, data.y_test)
            @test accuracy > 0  # Should have positive correlation
        end

        @testset "Variance Component Pipeline" begin
            # Simulate pedigree
            ped = simulate_pedigree(10, 2; seed=42)

            # Simulate phenotypes with pedigree structure
            data = simulate_animal_model_data(ped; h²=0.3, seed=42)

            # Estimate variance components with REML
            result = reml_animal_model(data.y, data.X, data.Z, data.A;
                                       max_iter=50)

            # Check estimates are reasonable
            @test result.variance_components[1] > 0  # σ²_a
            @test result.variance_components[2] > 0  # σ²_e
        end
    end

end  # Main testset

# =============================================================================
# Cleanup
# =============================================================================

# Remove test data directory
rm(test_data_dir, recursive=true, force=true)

println("\n✓ All tests completed successfully!")

