# =============================================================================
# Documentation Build Script for StatisticalLearningGenetics.jl
# =============================================================================
#
# This script uses Documenter.jl to build the documentation.
# Run with: julia --project=docs docs/make.jl
#
# =============================================================================

using Documenter

# Include the package
push!(LOAD_PATH, joinpath(@__DIR__, "../src"))

# Build documentation
makedocs(
    sitename = "StatisticalLearningGenetics.jl",
    authors = "StatisticalLearningGenetics Development Team",
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", nothing) == "true",
        canonical = "https://statisticallearninggenetics.github.io/StatisticalLearningGenetics.jl",
        assets = String[],
    ),
    modules = [],
    pages = [
        "Home" => "index.md",
        "Getting Started" => [
            "Installation" => "getting_started/installation.md",
            "Quick Start" => "getting_started/quickstart.md",
        ],
        "User Guide" => [
            "Linear Models" => "guide/linear_models.md",
            "Mixed Models" => "guide/mixed_models.md",
            "Quantitative Genetics" => "guide/quantitative_genetics.md",
            "Genomic Selection" => "guide/genomic_selection.md",
            "MCMC Methods" => "guide/mcmc.md",
        ],
        "Tutorials" => [
            "OLS and Ridge Regression" => "tutorials/regression.md",
            "BLUP and Animal Model" => "tutorials/blup.md",
            "Genomic Prediction" => "tutorials/genomic_prediction.md",
            "Bayesian Inference" => "tutorials/bayesian.md",
        ],
        "API Reference" => [
            "Core" => "api/core.md",
            "Linear Models" => "api/linear_models.md",
            "Mixed Models" => "api/mixed_models.md",
            "Genomic Selection" => "api/genomic_selection.md",
            "MCMC" => "api/mcmc.md",
            "Utilities" => "api/utilities.md",
        ],
        "Mathematical Background" => [
            "Statistical Theory" => "theory/statistics.md",
            "Quantitative Genetics Theory" => "theory/genetics.md",
            "Bayesian Methods" => "theory/bayesian.md",
        ],
    ],
    doctest = false,
)

# Deploy documentation (for CI)
deploydocs(
    repo = "github.com/statisticallearninggenetics/StatisticalLearningGenetics.jl.git",
    devbranch = "main",
)

