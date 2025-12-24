# =============================================================================
# validation.jl - Input validation and error handling utilities
# =============================================================================
#
# This module provides comprehensive input validation functions to ensure
# data integrity and provide informative error messages for users.
#
# Good validation is essential for:
# - Preventing cryptic errors deep in computations
# - Providing actionable feedback to users
# - Ensuring numerical stability
# - Maintaining data consistency across genetic analyses
#
# Author: StatisticalLearningGenetics Development Team
# =============================================================================

using LinearAlgebra

# =============================================================================
# Dimension Validation
# =============================================================================

"""
    validate_dimensions(y::AbstractVector, X::AbstractMatrix;
                        name_y::String="y", name_X::String="X")

Validate that response vector and design matrix have compatible dimensions.

# Arguments
- `y`: Response vector (n × 1)
- `X`: Design matrix (n × p)
- `name_y`: Name of y for error messages (default: "y")
- `name_X`: Name of X for error messages (default: "X")

# Throws
`DimensionMismatch` if dimensions are incompatible

# Example
```julia
y = rand(100)
X = rand(100, 5)
validate_dimensions(y, X)  # OK

X_bad = rand(50, 5)
validate_dimensions(y, X_bad)  # throws DimensionMismatch
```
"""
function validate_dimensions(y::AbstractVector, X::AbstractMatrix;
                             name_y::String="y", name_X::String="X")
    n_y = length(y)
    n_X, p = size(X)

    if n_y != n_X
        throw(DimensionMismatch(
            "Number of observations in $name_y ($n_y) must equal " *
            "number of rows in $name_X ($n_X)"
        ))
    end

    if p == 0
        throw(ArgumentError("$name_X must have at least one column"))
    end

    return (n=n_y, p=p)
end

"""
    validate_dimensions(y::AbstractVector, X::AbstractMatrix, Z::AbstractMatrix;
                        name_y::String="y", name_X::String="X", name_Z::String="Z")

Validate dimensions for mixed model with fixed (X) and random (Z) effects.
"""
function validate_dimensions(y::AbstractVector, X::AbstractMatrix, Z::AbstractMatrix;
                             name_y::String="y", name_X::String="X",
                             name_Z::String="Z")
    n_y = length(y)
    n_X, p = size(X)
    n_Z, q = size(Z)

    if n_y != n_X
        throw(DimensionMismatch(
            "Number of observations in $name_y ($n_y) must equal " *
            "rows in $name_X ($n_X)"
        ))
    end

    if n_y != n_Z
        throw(DimensionMismatch(
            "Number of observations in $name_y ($n_y) must equal " *
            "rows in $name_Z ($n_Z)"
        ))
    end

    return (n=n_y, p=p, q=q)
end

"""
    validate_square_matrix(A::AbstractMatrix; name::String="A")

Validate that a matrix is square.

# Throws
`DimensionMismatch` if matrix is not square
"""
function validate_square_matrix(A::AbstractMatrix; name::String="A")
    m, n = size(A)
    if m != n
        throw(DimensionMismatch(
            "$name must be square, got $m × $n"
        ))
    end
    return n
end

"""
    validate_symmetric_matrix(A::AbstractMatrix; name::String="A",
                              tol::Real=sqrt(eps()))

Validate that a matrix is symmetric (within tolerance).

# Throws
`ArgumentError` if matrix is not symmetric
"""
function validate_symmetric_matrix(A::AbstractMatrix; name::String="A",
                                   tol::Real=sqrt(eps()))
    n = validate_square_matrix(A, name=name)

    if !issymmetric(A)
        max_diff = maximum(abs.(A - A'))
        if max_diff > tol
            throw(ArgumentError(
                "$name must be symmetric (max asymmetry: $max_diff)"
            ))
        end
    end

    return n
end

"""
    validate_positive_definite(A::AbstractMatrix; name::String="A")

Validate that a matrix is positive definite.

# Throws
`ArgumentError` if matrix is not positive definite
"""
function validate_positive_definite(A::AbstractMatrix; name::String="A")
    n = validate_symmetric_matrix(A, name=name)

    if !is_positive_definite(A)
        min_eig = minimum(eigvals(Symmetric(A)))
        throw(ArgumentError(
            "$name must be positive definite (min eigenvalue: $min_eig)"
        ))
    end

    return n
end

# =============================================================================
# Numeric Value Validation
# =============================================================================

"""
    validate_positive(x::Real; name::String="x", strict::Bool=true)

Validate that a value is positive.

# Arguments
- `x`: Value to validate
- `name`: Name for error message
- `strict`: If true, require x > 0; if false, allow x ≥ 0

# Throws
`DomainError` if x is not positive (or non-negative if strict=false)
"""
function validate_positive(x::Real; name::String="x", strict::Bool=true)
    if strict
        if x <= 0
            throw(DomainError(x, "$name must be positive"))
        end
    else
        if x < 0
            throw(DomainError(x, "$name must be non-negative"))
        end
    end
    return x
end

"""
    validate_probability(p::Real; name::String="p")

Validate that a value is a valid probability (in [0, 1]).

# Throws
`DomainError` if p is not in [0, 1]
"""
function validate_probability(p::Real; name::String="p")
    if p < 0 || p > 1
        throw(DomainError(p, "$name must be in [0, 1]"))
    end
    return p
end

"""
    validate_in_range(x::Real, lower::Real, upper::Real;
                      name::String="x", lower_inclusive::Bool=true,
                      upper_inclusive::Bool=true)

Validate that a value is within a specified range.

# Arguments
- `x`: Value to validate
- `lower`: Lower bound
- `upper`: Upper bound
- `name`: Name for error message
- `lower_inclusive`: Include lower bound (default: true)
- `upper_inclusive`: Include upper bound (default: true)

# Throws
`DomainError` if x is outside the range
"""
function validate_in_range(x::Real, lower::Real, upper::Real;
                           name::String="x", lower_inclusive::Bool=true,
                           upper_inclusive::Bool=true)
    in_range = (lower_inclusive ? x >= lower : x > lower) &&
               (upper_inclusive ? x <= upper : x < upper)

    if !in_range
        lb = lower_inclusive ? "[" : "("
        ub = upper_inclusive ? "]" : ")"
        throw(DomainError(x, "$name must be in $lb$lower, $upper$ub"))
    end

    return x
end

"""
    validate_finite(x::Real; name::String="x")

Validate that a value is finite (not NaN or Inf).

# Throws
`DomainError` if x is NaN or Inf
"""
function validate_finite(x::Real; name::String="x")
    if !isfinite(x)
        throw(DomainError(x, "$name must be finite"))
    end
    return x
end

"""
    validate_finite(X::AbstractArray; name::String="X")

Validate that all elements of an array are finite.
"""
function validate_finite(X::AbstractArray; name::String="X")
    if any(!isfinite, X)
        n_bad = sum(!isfinite, X)
        throw(DomainError(X, "$name contains $n_bad non-finite values"))
    end
    return X
end

# =============================================================================
# Integer Validation
# =============================================================================

"""
    validate_positive_integer(n::Integer; name::String="n")

Validate that n is a positive integer.

# Throws
`DomainError` if n ≤ 0
"""
function validate_positive_integer(n::Integer; name::String="n")
    if n <= 0
        throw(DomainError(n, "$name must be a positive integer"))
    end
    return n
end

"""
    validate_nonnegative_integer(n::Integer; name::String="n")

Validate that n is a non-negative integer.

# Throws
`DomainError` if n < 0
"""
function validate_nonnegative_integer(n::Integer; name::String="n")
    if n < 0
        throw(DomainError(n, "$name must be a non-negative integer"))
    end
    return n
end

# =============================================================================
# MCMC Parameter Validation
# =============================================================================

"""
    validate_mcmc_params(niter::Int, burnin::Int, thin::Int)

Validate MCMC sampling parameters.

# Arguments
- `niter`: Total number of iterations
- `burnin`: Number of burn-in iterations
- `thin`: Thinning interval

# Returns
Number of samples that will be stored

# Throws
`ArgumentError` for invalid parameter combinations
"""
function validate_mcmc_params(niter::Int, burnin::Int, thin::Int)
    validate_positive_integer(niter, name="niter")
    validate_nonnegative_integer(burnin, name="burnin")
    validate_positive_integer(thin, name="thin")

    if burnin >= niter
        throw(ArgumentError(
            "burnin ($burnin) must be less than niter ($niter)"
        ))
    end

    n_post_burnin = niter - burnin
    n_stored = div(n_post_burnin, thin)

    if n_stored < 1
        throw(ArgumentError(
            "No samples would be stored with niter=$niter, burnin=$burnin, thin=$thin"
        ))
    end

    return n_stored
end

# =============================================================================
# Genetic Data Validation
# =============================================================================

"""
    validate_genotypes(G::AbstractMatrix; name::String="genotypes",
                       expected_coding::Symbol=:allele_count)

Validate genotype matrix format and values.

# Arguments
- `G`: Genotype matrix (n individuals × m markers)
- `name`: Name for error messages
- `expected_coding`: Expected genotype coding
  - `:allele_count`: Values in {0, 1, 2}
  - `:centered`: Centered values (any real)
  - `:standardized`: Standardized values (any real)

# Returns
Named tuple with dimensions and any warnings

# Throws
`ArgumentError` for invalid genotype values
"""
function validate_genotypes(G::AbstractMatrix; name::String="genotypes",
                            expected_coding::Symbol=:allele_count)
    n, m = size(G)

    if expected_coding == :allele_count
        # Check values are in {0, 1, 2} (allowing for missing as NaN)
        valid_values = [0.0, 1.0, 2.0]
        for j in 1:m
            for i in 1:n
                val = G[i, j]
                if !isnan(val) && !(val in valid_values)
                    throw(ArgumentError(
                        "$name[$i, $j] = $val is not a valid allele count (0, 1, or 2)"
                    ))
                end
            end
        end
    end

    # Check for missing values
    n_missing = sum(isnan, G)
    missing_rate = n_missing / length(G)

    warnings = String[]
    if missing_rate > 0.1
        push!(warnings, "High missing rate: $(round(missing_rate*100, digits=1))%")
    end

    return (n=n, m=m, missing_rate=missing_rate, warnings=warnings)
end

"""
    validate_pedigree(id::AbstractVector, sire::AbstractVector, dam::AbstractVector)

Validate pedigree information for consistency.

# Arguments
- `id`: Vector of individual IDs
- `sire`: Vector of sire IDs (can contain missing)
- `dam`: Vector of dam IDs (can contain missing)

# Checks
1. All vectors have the same length
2. IDs are unique
3. Parents appear before offspring (proper ordering)
4. Parents that exist are in the ID list

# Returns
Named tuple with validation results

# Throws
`ArgumentError` for invalid pedigree structure
"""
function validate_pedigree(id::AbstractVector, sire::AbstractVector,
                           dam::AbstractVector)
    n = length(id)

    # Check lengths
    if length(sire) != n || length(dam) != n
        throw(ArgumentError(
            "id, sire, and dam must have the same length"
        ))
    end

    # Check unique IDs
    if length(unique(id)) != n
        throw(ArgumentError("Individual IDs must be unique"))
    end

    id_set = Set(id)
    id_to_idx = Dict(id[i] => i for i in 1:n)

    warnings = String[]
    n_unknown_sire = 0
    n_unknown_dam = 0

    for i in 1:n
        # Check sire
        s = sire[i]
        if !ismissing(s) && !isnothing(s) && s != ""
            if s ∉ id_set
                n_unknown_sire += 1
            else
                sire_idx = id_to_idx[s]
                if sire_idx >= i
                    throw(ArgumentError(
                        "Sire '$(s)' of individual '$(id[i])' must appear before offspring"
                    ))
                end
            end
        end

        # Check dam
        d = dam[i]
        if !ismissing(d) && !isnothing(d) && d != ""
            if d ∉ id_set
                n_unknown_dam += 1
            else
                dam_idx = id_to_idx[d]
                if dam_idx >= i
                    throw(ArgumentError(
                        "Dam '$(d)' of individual '$(id[i])' must appear before offspring"
                    ))
                end
            end
        end
    end

    if n_unknown_sire > 0
        push!(warnings, "$n_unknown_sire individuals have unknown sires (treated as founders)")
    end
    if n_unknown_dam > 0
        push!(warnings, "$n_unknown_dam individuals have unknown dams (treated as founders)")
    end

    return (n=n, warnings=warnings)
end

"""
    validate_relationship_matrix(A::AbstractMatrix, n::Int;
                                 name::String="A", check_diagonal::Bool=true)

Validate a relationship matrix (pedigree-based or genomic).

# Arguments
- `A`: Relationship matrix (n × n)
- `n`: Expected dimension
- `name`: Name for error messages
- `check_diagonal`: If true, verify diagonal elements ≥ 1

# Checks
1. Matrix is square with correct dimension
2. Matrix is symmetric
3. Matrix is positive (semi)definite
4. Diagonal elements are ≥ 1 (for additive relationship matrices)

# Throws
`ArgumentError` for invalid relationship matrices
"""
function validate_relationship_matrix(A::AbstractMatrix, n::Int;
                                      name::String="A", check_diagonal::Bool=true)
    # Check dimensions
    size(A) == (n, n) || throw(DimensionMismatch(
        "$name must be $n × $n, got $(size(A, 1)) × $(size(A, 2))"
    ))

    # Check symmetry
    validate_symmetric_matrix(A, name=name)

    # Check positive semi-definiteness
    min_eig = minimum(eigvals(Symmetric(A)))
    if min_eig < -sqrt(eps())
        throw(ArgumentError(
            "$name must be positive semi-definite (min eigenvalue: $min_eig)"
        ))
    end

    # Check diagonal (for relationship matrices, should be ≥ 1)
    if check_diagonal
        min_diag = minimum(diag(A))
        if min_diag < 1.0 - sqrt(eps())
            @warn "$name has diagonal elements < 1 (min: $min_diag). " *
                  "This may indicate non-standard scaling."
        end
    end

    return true
end

# =============================================================================
# Model Validation
# =============================================================================

"""
    validate_prior_params(ν::Real, S::Real; name::String="prior")

Validate scaled inverse chi-squared prior parameters.

# Arguments
- `ν`: Degrees of freedom
- `S`: Scale parameter
- `name`: Name for error messages

# Notes
- ν > 0 is required for a valid distribution
- ν > 2 is required for finite mean: E[σ²] = νS/(ν-2)
- ν > 4 is required for finite variance

# Throws
`DomainError` for invalid parameters
"""
function validate_prior_params(ν::Real, S::Real; name::String="prior")
    validate_positive(ν, name="$name degrees of freedom (ν)")
    validate_positive(S, name="$name scale (S)")

    if ν <= 2
        @warn "With ν ≤ 2, the $name mean is infinite or undefined"
    end

    return true
end

"""
    validate_model_formula(y::AbstractVector, X::AbstractMatrix;
                           allow_intercept::Bool=true)

Validate that a linear model is well-specified.

# Checks
1. Response has no missing values (or handles them)
2. Design matrix has full column rank
3. No perfect collinearity

# Returns
Named tuple with model information
"""
function validate_model_formula(y::AbstractVector, X::AbstractMatrix;
                                allow_intercept::Bool=true)
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("y and X row counts must match"))

    # Check for missing values in response
    n_missing_y = sum(isnan, y)
    if n_missing_y > 0
        throw(ArgumentError(
            "Response y contains $n_missing_y missing values. " *
            "Please handle missing data before fitting."
        ))
    end

    # Check for missing values in design matrix
    n_missing_X = sum(isnan, X)
    if n_missing_X > 0
        throw(ArgumentError(
            "Design matrix X contains $n_missing_X missing values. " *
            "Please handle missing data before fitting."
        ))
    end

    # Check rank
    matrix_rank = rank(X)
    if matrix_rank < p
        throw(ArgumentError(
            "Design matrix X is rank deficient (rank $matrix_rank < $p columns). " *
            "This may indicate perfect collinearity."
        ))
    end

    # Check for intercept column
    has_intercept = any(all(X[:, j] .== 1.0) for j in 1:p)

    return (n=n, p=p, rank=matrix_rank, has_intercept=has_intercept)
end

# =============================================================================
# Utility Validation Functions
# =============================================================================

"""
    validate_file_exists(path::String)

Validate that a file exists and is readable.

# Throws
`ArgumentError` if file doesn't exist or isn't readable
"""
function validate_file_exists(path::String)
    if !isfile(path)
        throw(ArgumentError("File not found: $path"))
    end

    try
        open(path, "r") do f
            # Just check we can open it
        end
    catch e
        throw(ArgumentError("Cannot read file: $path\n$(e.msg)"))
    end

    return true
end

"""
    validate_directory_exists(path::String; create::Bool=false)

Validate that a directory exists or optionally create it.

# Arguments
- `path`: Directory path
- `create`: If true, create directory if it doesn't exist

# Throws
`ArgumentError` if directory doesn't exist and create=false
"""
function validate_directory_exists(path::String; create::Bool=false)
    if !isdir(path)
        if create
            mkpath(path)
        else
            throw(ArgumentError("Directory not found: $path"))
        end
    end
    return true
end

"""
    @validate_args(expr)

Macro for validating function arguments with cleaner syntax.

# Example
```julia
function my_function(x::Real, n::Int)
    @validate_args begin
        x > 0 || "x must be positive"
        n >= 1 || "n must be at least 1"
        isfinite(x) || "x must be finite"
    end
    # ... function body
end
```
"""
macro validate_args(block)
    # This is a placeholder for a more sophisticated validation DSL
    # In practice, we use explicit validation functions above
    return esc(block)
end
