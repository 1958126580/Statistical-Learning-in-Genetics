# Installation

## Requirements

- Julia 1.9 or later (1.10+ recommended for best performance)
- 64-bit operating system (Linux, macOS, or Windows)

## Standard Installation

Install StatisticalLearningGenetics.jl using Julia's package manager:

```julia
using Pkg
Pkg.add("StatisticalLearningGenetics")
```

## Development Installation

For the latest development version:

```julia
using Pkg
Pkg.add(url="https://github.com/statisticallearninggenetics/StatisticalLearningGenetics.jl")
```

Or clone the repository:

```bash
git clone https://github.com/statisticallearninggenetics/StatisticalLearningGenetics.jl
cd StatisticalLearningGenetics.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

## Dependencies

The package automatically installs required dependencies:

| Package | Purpose |
|---------|---------|
| LinearAlgebra | Matrix operations |
| Statistics | Statistical functions |
| Distributions | Probability distributions |
| StatsBase | Statistical utilities |
| SpecialFunctions | Gamma, beta functions |
| ForwardDiff | Automatic differentiation |
| Optim | Optimization algorithms |
| ProgressMeter | Progress bars |

## Verification

Verify installation:

```julia
using StatisticalLearningGenetics

# Run basic test
X = randn(100, 5)
y = X * [1.0, 2.0, -1.0, 0.5, 1.5] + 0.5 * randn(100)
result = fit(OrdinaryLeastSquares, X, y)
println("R² = ", result.r_squared)
```

## Running Tests

```julia
using Pkg
Pkg.test("StatisticalLearningGenetics")
```

## Troubleshooting

### Package Installation Issues

If you encounter issues, try updating your registry:

```julia
using Pkg
Pkg.Registry.update()
Pkg.add("StatisticalLearningGenetics")
```

### Memory Issues

For large genomic datasets, ensure sufficient memory:

```julia
# Check available memory
Sys.free_memory() / 1e9  # GB
```

### Performance Tips

Enable BLAS threading for better performance with large matrices:

```julia
using LinearAlgebra
BLAS.set_num_threads(Threads.nthreads())
```

