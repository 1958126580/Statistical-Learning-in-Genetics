# =============================================================================
# matrix_utils.jl - Matrix operations and utilities for statistical genetics
# =============================================================================
#
# This module provides essential matrix operations used throughout the package,
# including utilities for positive definiteness, Cholesky decomposition,
# Kronecker products, and specialized operations for genetic covariance matrices.
#
# These utilities are fundamental to:
# - Mixed model equations (Henderson's equations)
# - Variance component estimation (REML)
# - Genomic relationship matrix computations
# - MCMC sampling from multivariate distributions
#
# Author: StatisticalLearningGenetics Development Team
# Reference: Sorensen & Gianola (2019), Appendix on Matrix Algebra
# =============================================================================

using LinearAlgebra
using SparseArrays

# =============================================================================
# Positive Definiteness Utilities
# =============================================================================

"""
    is_positive_definite(A::AbstractMatrix; tol::Real=CHOLESKY_TOL) -> Bool

Check if matrix A is positive definite using Cholesky decomposition.

A symmetric matrix A is positive definite if and only if all its eigenvalues
are positive, which is equivalent to a successful Cholesky decomposition.

# Arguments
- `A`: Square symmetric matrix to test
- `tol`: Tolerance for numerical comparison (default: `CHOLESKY_TOL`)

# Returns
`true` if A is positive definite, `false` otherwise

# Example
```julia
A = [4.0 2.0; 2.0 5.0]
is_positive_definite(A)  # true

B = [1.0 2.0; 2.0 1.0]
is_positive_definite(B)  # false (eigenvalues: 3, -1)
```

# Notes
Uses `cholesky` with `check=false` for efficiency.
The matrix should be symmetric; asymmetric matrices will fail.
"""
function is_positive_definite(A::AbstractMatrix{T}; tol::Real=CHOLESKY_TOL) where T<:Real
    n = size(A, 1)
    size(A, 2) == n || return false

    # Check symmetry
    issymmetric(A) || return false

    # Attempt Cholesky decomposition
    try
        chol = cholesky(Symmetric(A), check=false)
        return issuccess(chol)
    catch
        return false
    end
end

"""
    make_positive_definite(A::AbstractMatrix; ε::Real=CHOLESKY_TOL) -> Matrix

Ensure matrix A is positive definite by adding to diagonal if necessary.

If A is not positive definite, we find the minimum eigenvalue λ_min and add
(|λ_min| + ε)I to ensure all eigenvalues are at least ε.

# Arguments
- `A`: Square matrix to modify
- `ε`: Minimum desired eigenvalue (default: `CHOLESKY_TOL`)

# Returns
A positive definite matrix

# Method
1. If A is already positive definite, return A unchanged
2. Compute minimum eigenvalue λ_min
3. If λ_min < ε, add (ε - λ_min)I to diagonal

# Example
```julia
A = [1.0 2.0; 2.0 1.0]  # Not positive definite
A_pd = make_positive_definite(A)
is_positive_definite(A_pd)  # true
```

# Reference
This "ridge adjustment" is commonly used in genetic covariance matrices
that may become singular due to collinearity among relatives.
Sorensen & Gianola (2002), Section 13.2
"""
function make_positive_definite(A::AbstractMatrix{T}; ε::Real=CHOLESKY_TOL) where T<:Real
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("Matrix must be square"))

    # Make symmetric
    A_sym = (A + A') / 2

    # Check if already positive definite
    if is_positive_definite(A_sym, tol=ε)
        return A_sym
    end

    # Compute eigenvalues
    λ = eigvals(Symmetric(A_sym))
    λ_min = minimum(λ)

    # Add to diagonal to ensure positive definiteness
    if λ_min < ε
        adjustment = ε - λ_min + sqrt(eps(T))
        return A_sym + adjustment * I
    end

    return A_sym
end

"""
    safe_cholesky(A::AbstractMatrix; ε::Real=CHOLESKY_TOL) -> Cholesky

Perform Cholesky decomposition with automatic regularization if needed.

For numerical stability, if the initial Cholesky fails, the matrix is
regularized by adding a small value to the diagonal.

# Arguments
- `A`: Symmetric positive semi-definite matrix
- `ε`: Regularization parameter (default: `CHOLESKY_TOL`)

# Returns
Cholesky decomposition object

# Example
```julia
A = compute_genomic_relationship(genotypes)  # May be singular
L = safe_cholesky(A)
x = L \\ b  # Solve system
```
"""
function safe_cholesky(A::AbstractMatrix{T}; ε::Real=CHOLESKY_TOL) where T<:Real
    A_sym = Symmetric((A + A') / 2)

    # Try standard Cholesky first
    chol = cholesky(A_sym, check=false)
    if issuccess(chol)
        return chol
    end

    # Regularize and retry
    A_pd = make_positive_definite(A, ε=ε)
    return cholesky(Symmetric(A_pd))
end

# =============================================================================
# Kronecker Product Utilities
# =============================================================================

"""
    kronecker(A::AbstractMatrix, B::AbstractMatrix) -> Matrix

Compute the Kronecker product A ⊗ B.

The Kronecker product of an m×n matrix A and a p×q matrix B is the mp×nq
block matrix where each element aᵢⱼ is replaced by the block aᵢⱼB.

# Arguments
- `A`: First matrix (m × n)
- `B`: Second matrix (p × q)

# Returns
Kronecker product matrix (mp × nq)

# Example
```julia
A = [1 2; 3 4]
B = [1 0; 0 1]
K = kronecker(A, B)  # 4×4 block diagonal matrix
```

# Application in Genetics
The Kronecker product is essential for:
- Multi-trait models: Var(u) = G ⊗ A where G is genetic covariance
  between traits and A is relationship matrix
- Repeated measures models
- Spatial models

# Reference
Sorensen & Gianola (2002), Appendix A
"""
function kronecker(A::AbstractMatrix, B::AbstractMatrix)
    return kron(A, B)
end

"""
    kronecker_solve(A::AbstractMatrix, B::AbstractMatrix, C::AbstractMatrix) -> Matrix

Solve the matrix equation AXB' = C efficiently using Kronecker structure.

Instead of forming the full Kronecker product (B ⊗ A) and vectorizing,
this function exploits the structure for efficiency.

# Arguments
- `A`: Left matrix (m × m)
- `B`: Right matrix (n × n)
- `C`: Right-hand side matrix (m × n)

# Returns
Solution matrix X (m × n) such that AXB' = C

# Method
Using the vec operator: vec(AXB') = (B ⊗ A)vec(X)
We solve using X = A⁻¹CB'⁻¹ for non-singular A, B.

# Example
```julia
A = rand(3, 3); A = A'A  # Make positive definite
B = rand(4, 4); B = B'B
C = rand(3, 4)
X = kronecker_solve(A, B, C)
# Verify: A * X * B' ≈ C
```
"""
function kronecker_solve(A::AbstractMatrix{T}, B::AbstractMatrix{T},
                         C::AbstractMatrix{T}) where T<:Real
    # X = A⁻¹ C B'^{-1}
    X = A \ C
    return X / B'
end

# =============================================================================
# Vectorization and Matrix Reshaping
# =============================================================================

"""
    vec_to_matrix(v::AbstractVector, m::Int, n::Int; byrow::Bool=false) -> Matrix

Reshape a vector into an m×n matrix.

# Arguments
- `v`: Vector of length m*n
- `m`: Number of rows
- `n`: Number of columns
- `byrow`: If true, fill by rows (default: false, fill by columns)

# Returns
m×n matrix

# Example
```julia
v = [1, 2, 3, 4, 5, 6]
M = vec_to_matrix(v, 2, 3)  # [1 3 5; 2 4 6] (column-major)
M = vec_to_matrix(v, 2, 3, byrow=true)  # [1 2 3; 4 5 6]
```
"""
function vec_to_matrix(v::AbstractVector{T}, m::Int, n::Int;
                       byrow::Bool=false) where T
    length(v) == m * n || throw(DimensionMismatch(
        "Vector length ($(length(v))) must equal m*n ($m*$n = $(m*n))"
    ))

    if byrow
        return permutedims(reshape(v, n, m))
    else
        return reshape(v, m, n)
    end
end

"""
    matrix_to_vec(M::AbstractMatrix; byrow::Bool=false) -> Vector

Flatten a matrix into a vector.

# Arguments
- `M`: Matrix to vectorize
- `byrow`: If true, concatenate rows (default: false, concatenate columns)

# Returns
Vector of length m*n

# Example
```julia
M = [1 2 3; 4 5 6]
v = matrix_to_vec(M)  # [1, 4, 2, 5, 3, 6] (column-major)
v = matrix_to_vec(M, byrow=true)  # [1, 2, 3, 4, 5, 6]
```
"""
function matrix_to_vec(M::AbstractMatrix; byrow::Bool=false)
    if byrow
        return vec(permutedims(M))
    else
        return vec(M)
    end
end

"""
    vech(A::AbstractMatrix) -> Vector

Extract lower triangular elements of a symmetric matrix (half-vectorization).

For a symmetric matrix, stores unique elements in column-major order.
Commonly used for storing covariance matrices efficiently.

# Arguments
- `A`: Symmetric matrix (n × n)

# Returns
Vector of length n(n+1)/2 containing lower triangular elements

# Example
```julia
A = [1 2 3; 2 4 5; 3 5 6]
vech(A)  # [1, 2, 3, 4, 5, 6]
```
"""
function vech(A::AbstractMatrix{T}) where T
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("Matrix must be square"))

    k = n * (n + 1) ÷ 2
    v = Vector{T}(undef, k)

    idx = 1
    for j in 1:n
        for i in j:n
            v[idx] = A[i, j]
            idx += 1
        end
    end

    return v
end

"""
    unvech(v::AbstractVector) -> Matrix

Reconstruct a symmetric matrix from its half-vectorization.

Inverse operation of `vech`.

# Arguments
- `v`: Vector of length n(n+1)/2

# Returns
Symmetric matrix (n × n)

# Example
```julia
v = [1, 2, 3, 4, 5, 6]
unvech(v)  # [1 2 3; 2 4 5; 3 5 6]
```
"""
function unvech(v::AbstractVector{T}) where T
    k = length(v)
    # Solve n(n+1)/2 = k for n
    n = Int((-1 + sqrt(1 + 8k)) / 2)
    n * (n + 1) ÷ 2 == k || throw(DimensionMismatch(
        "Vector length ($k) is not a valid half-vectorization length"
    ))

    A = Matrix{T}(undef, n, n)

    idx = 1
    for j in 1:n
        for i in j:n
            A[i, j] = v[idx]
            A[j, i] = v[idx]
            idx += 1
        end
    end

    return A
end

# =============================================================================
# Specialized Matrix Operations
# =============================================================================

"""
    schur_complement(M::AbstractMatrix, n1::Int) -> Matrix

Compute the Schur complement of the upper-left block of a partitioned matrix.

For M = [A B; C D] partitioned with A being n1×n1, the Schur complement
of A in M is: S = D - CA⁻¹B

# Arguments
- `M`: Partitioned matrix
- `n1`: Size of upper-left block A

# Returns
Schur complement matrix

# Application
Used in Henderson's mixed model equations for computing:
- Variance of prediction errors
- Marginal distributions from joint distributions

# Reference
Henderson (1984); Sorensen & Gianola (2002), Chapter 13
"""
function schur_complement(M::AbstractMatrix{T}, n1::Int) where T<:Real
    n = size(M, 1)
    size(M, 2) == n || throw(DimensionMismatch("Matrix must be square"))
    0 < n1 < n || throw(ArgumentError("n1 must be between 1 and n-1"))

    A = M[1:n1, 1:n1]
    B = M[1:n1, (n1+1):n]
    C = M[(n1+1):n, 1:n1]
    D = M[(n1+1):n, (n1+1):n]

    return D - C * (A \ B)
end

"""
    block_diagonal(blocks::Vector{<:AbstractMatrix}) -> Matrix

Construct a block diagonal matrix from a list of blocks.

# Arguments
- `blocks`: Vector of square matrices

# Returns
Block diagonal matrix

# Example
```julia
A = [1 2; 3 4]
B = [5 6 7; 8 9 10; 11 12 13]
D = block_diagonal([A, B])  # 5×5 block diagonal
```
"""
function block_diagonal(blocks::Vector{<:AbstractMatrix{T}}) where T<:Real
    n_total = sum(size(B, 1) for B in blocks)
    D = zeros(T, n_total, n_total)

    offset = 0
    for B in blocks
        n = size(B, 1)
        D[(offset+1):(offset+n), (offset+1):(offset+n)] = B
        offset += n
    end

    return D
end

"""
    sparse_block_diagonal(blocks::Vector{<:AbstractMatrix}) -> SparseMatrixCSC

Construct a sparse block diagonal matrix from a list of blocks.

More memory efficient than dense block_diagonal for large sparse systems.

# Arguments
- `blocks`: Vector of square matrices

# Returns
Sparse block diagonal matrix
"""
function sparse_block_diagonal(blocks::Vector{<:AbstractMatrix{T}}) where T<:Real
    return blockdiag([sparse(B) for B in blocks]...)
end

"""
    trace_product(A::AbstractMatrix, B::AbstractMatrix) -> Real

Compute tr(AB) efficiently without forming the full product.

Uses the identity tr(AB) = ∑ᵢⱼ Aᵢⱼ Bⱼᵢ = sum(A .* B')

# Arguments
- `A`: First matrix (m × n)
- `B`: Second matrix (n × m)

# Returns
Trace of the product AB

# Example
```julia
A = rand(100, 100)
B = rand(100, 100)
tr_ab = trace_product(A, B)  # Much faster than tr(A * B)
```
"""
function trace_product(A::AbstractMatrix{T}, B::AbstractMatrix{T}) where T<:Real
    size(A, 2) == size(B, 1) || throw(DimensionMismatch(
        "Inner dimensions must match for matrix product"
    ))
    size(A, 1) == size(B, 2) || throw(DimensionMismatch(
        "Product must be square to have a trace"
    ))

    # tr(AB) = sum of element-wise products of A and B'
    return sum(A .* transpose(B))
end

"""
    woodbury_inverse(A_inv::AbstractMatrix, U::AbstractMatrix,
                     C::AbstractMatrix, V::AbstractMatrix) -> Matrix

Compute (A + UCV)⁻¹ using the Woodbury matrix identity.

The Woodbury formula:
    (A + UCV)⁻¹ = A⁻¹ - A⁻¹U(C⁻¹ + VA⁻¹U)⁻¹VA⁻¹

This is efficient when A⁻¹ is known and the rank of UCV is small.

# Arguments
- `A_inv`: Inverse of matrix A (n × n)
- `U`: Left factor (n × k)
- `C`: Center matrix (k × k)
- `V`: Right factor (k × n)

# Returns
Inverse of (A + UCV)

# Application
Used in efficient updates of covariance matrices and in REML estimation.

# Reference
Woodbury (1950); Sorensen & Gianola (2002), Appendix
"""
function woodbury_inverse(A_inv::AbstractMatrix{T}, U::AbstractMatrix{T},
                          C::AbstractMatrix{T}, V::AbstractMatrix{T}) where T<:Real
    # Validate dimensions
    n = size(A_inv, 1)
    k = size(C, 1)

    size(A_inv, 2) == n || throw(DimensionMismatch("A_inv must be square"))
    size(U) == (n, k) || throw(DimensionMismatch("U must be n×k"))
    size(C, 2) == k || throw(DimensionMismatch("C must be square"))
    size(V) == (k, n) || throw(DimensionMismatch("V must be k×n"))

    # Woodbury formula
    A_inv_U = A_inv * U
    inner = C \ I + V * A_inv_U
    return A_inv - A_inv_U * (inner \ (V * A_inv))
end

"""
    solve_symmetric(A::Symmetric, b::AbstractVector) -> Vector

Solve Ax = b for symmetric positive definite A using Cholesky decomposition.

# Arguments
- `A`: Symmetric positive definite matrix
- `b`: Right-hand side vector

# Returns
Solution vector x
"""
function solve_symmetric(A::Symmetric{T}, b::AbstractVector{T}) where T<:Real
    chol = safe_cholesky(A)
    return chol \ b
end

"""
    solve_symmetric(A::Symmetric, B::AbstractMatrix) -> Matrix

Solve AX = B for symmetric positive definite A.
"""
function solve_symmetric(A::Symmetric{T}, B::AbstractMatrix{T}) where T<:Real
    chol = safe_cholesky(A)
    return chol \ B
end

# =============================================================================
# Generalized Inverse
# =============================================================================

"""
    generalized_inverse(A::AbstractMatrix; tol::Real=SINGULARITY_TOL) -> Matrix

Compute the Moore-Penrose generalized inverse (pseudoinverse) of A.

For rank-deficient matrices, the generalized inverse satisfies:
- AA⁺A = A
- A⁺AA⁺ = A⁺
- (AA⁺)' = AA⁺
- (A⁺A)' = A⁺A

# Arguments
- `A`: Matrix (m × n)
- `tol`: Tolerance for determining rank (default: `SINGULARITY_TOL`)

# Returns
Moore-Penrose inverse (n × m)

# Example
```julia
A = [1 2; 2 4]  # Rank 1 matrix
A_plus = generalized_inverse(A)
A * A_plus * A ≈ A  # true
```

# Application in Genetics
Used for singular design matrices in unbalanced genetic data
and for inverting singular relationship matrices.

# Reference
Henderson (1984); Sorensen & Gianola (2002)
"""
function generalized_inverse(A::AbstractMatrix{T}; tol::Real=SINGULARITY_TOL) where T<:Real
    F = svd(A)
    # Find numerical rank
    r = sum(F.S .> tol * maximum(F.S))

    if r == 0
        return zeros(T, size(A, 2), size(A, 1))
    end

    # A⁺ = V * Σ⁺ * U'
    Σ_inv = zeros(T, length(F.S))
    Σ_inv[1:r] = 1.0 ./ F.S[1:r]

    return F.Vt' * Diagonal(Σ_inv) * F.U'
end

# =============================================================================
# Covariance Matrix Operations
# =============================================================================

"""
    cov_to_cor(Σ::AbstractMatrix) -> Tuple{Matrix, Vector}

Convert a covariance matrix to a correlation matrix and standard deviations.

# Arguments
- `Σ`: Covariance matrix

# Returns
- `R`: Correlation matrix
- `σ`: Vector of standard deviations

# Example
```julia
Σ = [4.0 2.0; 2.0 9.0]
R, σ = cov_to_cor(Σ)
# R = [1.0 0.333; 0.333 1.0], σ = [2.0, 3.0]
```
"""
function cov_to_cor(Σ::AbstractMatrix{T}) where T<:Real
    n = size(Σ, 1)
    σ = sqrt.(diag(Σ))
    R = zeros(T, n, n)

    for i in 1:n
        for j in 1:n
            if σ[i] > 0 && σ[j] > 0
                R[i, j] = Σ[i, j] / (σ[i] * σ[j])
            elseif i == j
                R[i, j] = one(T)
            end
        end
    end

    return R, σ
end

"""
    cor_to_cov(R::AbstractMatrix, σ::AbstractVector) -> Matrix

Convert a correlation matrix and standard deviations to a covariance matrix.

# Arguments
- `R`: Correlation matrix
- `σ`: Vector of standard deviations

# Returns
Covariance matrix Σ where Σᵢⱼ = σᵢσⱼRᵢⱼ
"""
function cor_to_cov(R::AbstractMatrix{T}, σ::AbstractVector{T}) where T<:Real
    n = size(R, 1)
    length(σ) == n || throw(DimensionMismatch("σ length must match R dimension"))

    D = Diagonal(σ)
    return D * R * D
end

"""
    nearest_correlation_matrix(M::AbstractMatrix; max_iter::Int=100,
                               tol::Real=1e-8) -> Matrix

Find the nearest correlation matrix to M in Frobenius norm.

Uses the alternating projection algorithm of Higham (2002).
Projects onto the set of symmetric matrices with unit diagonal
and the cone of positive semidefinite matrices.

# Arguments
- `M`: Approximate correlation matrix
- `max_iter`: Maximum iterations (default: 100)
- `tol`: Convergence tolerance (default: 1e-8)

# Returns
Valid correlation matrix closest to M

# Application
Useful when estimated correlation matrices violate positive definiteness
due to estimation error or missing data patterns.
"""
function nearest_correlation_matrix(M::AbstractMatrix{T};
                                    max_iter::Int=100,
                                    tol::Real=1e-8) where T<:Real
    n = size(M, 1)
    size(M, 2) == n || throw(DimensionMismatch("Matrix must be square"))

    Y = copy(M)
    S = zeros(T, n, n)

    for iter in 1:max_iter
        R = Y - S

        # Project onto positive semidefinite cone
        F = eigen(Symmetric(R))
        λ = max.(F.values, 0)
        X = F.vectors * Diagonal(λ) * F.vectors'

        S = X - R
        Y_new = copy(X)

        # Project onto matrices with unit diagonal
        for i in 1:n
            Y_new[i, i] = one(T)
        end

        # Check convergence
        if norm(Y_new - Y) < tol * norm(Y)
            return Y_new
        end

        Y = Y_new
    end

    @warn "nearest_correlation_matrix did not converge in $max_iter iterations"
    return Y
end
