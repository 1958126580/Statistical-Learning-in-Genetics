# =============================================================================
# henderson.jl - Henderson's Mixed Model Equations
# =============================================================================
#
# C.R. Henderson developed the Mixed Model Equations (MME) that revolutionized
# genetic evaluation by providing an efficient way to compute BLUP.
#
# The MME avoid computing V⁻¹ directly by using the relationship matrix
# inverse A⁻¹, which has a sparse recursive structure.
#
# Author: StatisticalLearningGenetics Development Team
# Reference: Henderson (1984); Mrode (2014); Sorensen & Gianola (2019)
# =============================================================================

using LinearAlgebra
using SparseArrays

# =============================================================================
# Henderson's Mixed Model Equations
# =============================================================================

"""
    henderson_mme(X::AbstractMatrix, Z::AbstractMatrix, y::AbstractVector,
                  G_inv::AbstractMatrix, R_inv::AbstractMatrix) -> NamedTuple

Construct Henderson's Mixed Model Equations.

For the model: y = Xβ + Zu + ε with u ~ N(0, G), ε ~ N(0, R)

The MME are:
    [X'R⁻¹X    X'R⁻¹Z      ] [β]   [X'R⁻¹y]
    [Z'R⁻¹X    Z'R⁻¹Z + G⁻¹] [u] = [Z'R⁻¹y]

Or in abbreviated form: Cs = r

# Arguments
- `X`: Fixed effects design matrix (n × p)
- `Z`: Random effects design matrix (n × q)
- `y`: Response vector (n × 1)
- `G_inv`: Inverse of random effect covariance (q × q)
- `R_inv`: Inverse of residual covariance (n × n)

# Returns
Named tuple with:
- `C`: Coefficient matrix of MME
- `rhs`: Right-hand side vector
- `n`: Number of observations
- `p`: Number of fixed effects
- `q`: Number of random effects

# Example
```julia
# Simple animal model
n, p = 100, 1
X = ones(n, p)
Z = I(n)
A_inv = compute_A_inverse(pedigree)
R_inv = (1/σ²_e) * I(n)
G_inv = (1/σ²_a) * A_inv

mme = henderson_mme(X, Z, y, G_inv, R_inv)
solution = solve_mme(mme)
```

# Reference
Henderson (1984), Applications of Linear Models in Animal Breeding
"""
function henderson_mme(X::AbstractMatrix{T}, Z::AbstractMatrix{T},
                       y::AbstractVector{T}, G_inv::AbstractMatrix{T},
                       R_inv::AbstractMatrix{T}) where T<:Real
    n, p = size(X)
    q = size(Z, 2)

    # Validate dimensions
    length(y) == n || throw(DimensionMismatch("y must have $n elements"))
    size(Z, 1) == n || throw(DimensionMismatch("Z must have $n rows"))
    size(G_inv) == (q, q) || throw(DimensionMismatch("G_inv must be $q × $q"))
    size(R_inv) == (n, n) || throw(DimensionMismatch("R_inv must be $n × $n"))

    # Compute MME components
    XtRinv = X' * R_inv
    ZtRinv = Z' * R_inv

    C11 = XtRinv * X
    C12 = XtRinv * Z
    C21 = ZtRinv * X
    C22 = ZtRinv * Z + G_inv

    rhs1 = XtRinv * y
    rhs2 = ZtRinv * y

    # Assemble full system
    C = [C11 C12; C21 C22]
    rhs = [rhs1; rhs2]

    return (C = C, rhs = rhs, n = n, p = p, q = q)
end

"""
    henderson_mme_simple(X::AbstractMatrix, Z::AbstractMatrix, y::AbstractVector,
                         A_inv::AbstractMatrix, λ::Real) -> NamedTuple

Simplified Henderson's MME for models with R = Iσ²_e.

When R = Iσ²_e, R⁻¹ = I/σ²_e can be absorbed into λ = σ²_e/σ²_a:

    [X'X    X'Z        ] [β]   [X'y]
    [Z'X    Z'Z + λA⁻¹] [u] = [Z'y]

# Arguments
- `X`: Fixed effects design matrix
- `Z`: Random effects design matrix
- `y`: Response vector
- `A_inv`: Inverse of relationship matrix
- `λ`: Variance ratio σ²_e/σ²_a

# Returns
Named tuple with coefficient matrix and RHS
"""
function henderson_mme_simple(X::AbstractMatrix{T}, Z::AbstractMatrix{T},
                               y::AbstractVector{T}, A_inv::AbstractMatrix{T},
                               λ::Real) where T<:Real
    n, p = size(X)
    q = size(Z, 2)

    XtX = X' * X
    XtZ = X' * Z
    ZtX = Z' * X
    ZtZ = Z' * Z

    Xty = X' * y
    Zty = Z' * y

    C11 = XtX
    C12 = XtZ
    C21 = ZtX
    C22 = ZtZ + λ * A_inv

    C = [C11 C12; C21 C22]
    rhs = [Xty; Zty]

    return (C = C, rhs = rhs, n = n, p = p, q = q, λ = λ)
end

"""
    solve_mme(mme::NamedTuple; method::Symbol=:direct) -> NamedTuple

Solve the Mixed Model Equations.

# Arguments
- `mme`: MME from `henderson_mme()`
- `method`: Solution method
  - `:direct`: Direct inversion (accurate but O(n³))
  - `:pcg`: Preconditioned conjugate gradient (for large sparse systems)
  - `:gauss_seidel`: Gauss-Seidel iteration

# Returns
Named tuple with:
- `β`: Fixed effects (BLUE)
- `u`: Random effects (BLUP)
- `C_inv`: Inverse of coefficient matrix (if computed)
"""
function solve_mme(mme::NamedTuple; method::Symbol=:direct)
    C = mme.C
    rhs = mme.rhs
    p = mme.p
    q = mme.q

    if method == :direct
        C_inv = inv(Symmetric(C))
        solution = C_inv * rhs
        β = solution[1:p]
        u = solution[(p+1):end]
        return (β = β, u = u, C_inv = C_inv)

    elseif method == :pcg
        solution, history = _solve_pcg(C, rhs)
        β = solution[1:p]
        u = solution[(p+1):end]
        return (β = β, u = u, C_inv = nothing, iterations = length(history))

    elseif method == :gauss_seidel
        solution, iters = _solve_gauss_seidel(C, rhs)
        β = solution[1:p]
        u = solution[(p+1):end]
        return (β = β, u = u, C_inv = nothing, iterations = iters)

    else
        throw(ArgumentError("Unknown method: $method"))
    end
end

"""
    _solve_pcg(A, b; tol=1e-10, max_iter=1000) -> Tuple

Solve Ax = b using Preconditioned Conjugate Gradient.
Uses diagonal preconditioner.
"""
function _solve_pcg(A::AbstractMatrix{T}, b::AbstractVector{T};
                    tol::Real=1e-10, max_iter::Int=1000) where T<:Real
    n = length(b)

    # Diagonal preconditioner
    M_inv = Diagonal(1.0 ./ diag(A))

    x = zeros(T, n)
    r = b - A * x
    z = M_inv * r
    p = copy(z)

    residual_history = T[]

    for k in 1:max_iter
        Ap = A * p
        α = dot(r, z) / dot(p, Ap)

        x += α * p
        r_new = r - α * Ap

        push!(residual_history, norm(r_new))

        if norm(r_new) < tol
            return (x, residual_history)
        end

        z_new = M_inv * r_new
        β = dot(r_new, z_new) / dot(r, z)

        p = z_new + β * p
        r = r_new
        z = z_new
    end

    @warn "PCG did not converge in $max_iter iterations"
    return (x, residual_history)
end

"""
    _solve_gauss_seidel(A, b; tol=1e-10, max_iter=1000) -> Tuple

Solve Ax = b using Gauss-Seidel iteration.
"""
function _solve_gauss_seidel(A::AbstractMatrix{T}, b::AbstractVector{T};
                              tol::Real=1e-10, max_iter::Int=1000) where T<:Real
    n = length(b)
    x = zeros(T, n)

    for iter in 1:max_iter
        x_old = copy(x)

        for i in 1:n
            σ = 0.0
            for j in 1:n
                if j != i
                    σ += A[i, j] * x[j]
                end
            end
            x[i] = (b[i] - σ) / A[i, i]
        end

        if maximum(abs.(x - x_old)) < tol
            return (x, iter)
        end
    end

    @warn "Gauss-Seidel did not converge in $max_iter iterations"
    return (x, max_iter)
end

# =============================================================================
# Sparse MME for Large-Scale Genetic Evaluation
# =============================================================================

"""
    sparse_mme(X::AbstractMatrix, Z::SparseMatrixCSC, y::AbstractVector,
               A_inv::SparseMatrixCSC, λ::Real) -> NamedTuple

Construct MME using sparse matrices for large-scale evaluation.

For evaluations with millions of animals, sparse MME are essential.
The relationship matrix inverse A⁻¹ and incidence matrices are sparse.

# Arguments
- `X`: Fixed effects design (often dense)
- `Z`: Random effects incidence (sparse, one 1 per row)
- `y`: Response vector
- `A_inv`: Sparse inverse relationship matrix
- `λ`: Variance ratio

# Returns
Named tuple with sparse coefficient matrix and RHS
"""
function sparse_mme(X::AbstractMatrix{T}, Z::SparseMatrixCSC{T},
                    y::AbstractVector{T}, A_inv::SparseMatrixCSC{T},
                    λ::Real) where T<:Real
    p = size(X, 2)
    q = size(Z, 2)

    # Convert X to sparse if needed
    X_sp = sparse(X)

    # Compute sparse MME components
    ZtZ = Z' * Z
    XtX = X_sp' * X_sp
    XtZ = X_sp' * Z
    ZtX = Z' * X_sp

    Xty = X_sp' * y
    Zty = Z' * y

    # Build coefficient matrix
    C11 = XtX
    C12 = XtZ
    C21 = ZtX
    C22 = ZtZ + λ * A_inv

    C = [C11 C12; C21 C22]
    rhs = [Xty; Zty]

    return (C = C, rhs = rhs, p = p, q = q)
end

"""
    solve_sparse_mme(mme::NamedTuple; method::Symbol=:pcg) -> NamedTuple

Solve sparse MME.

For large-scale genetic evaluation, iterative methods are required.
"""
function solve_sparse_mme(mme::NamedTuple; method::Symbol=:pcg,
                          tol::Real=1e-10, max_iter::Int=1000)
    C = mme.C
    rhs = mme.rhs
    p = mme.p

    if method == :pcg
        solution, history = _solve_pcg(Matrix(C), Vector(rhs), tol=tol, max_iter=max_iter)
    elseif method == :gauss_seidel
        solution, iters = _solve_gauss_seidel(Matrix(C), Vector(rhs),
                                               tol=tol, max_iter=max_iter)
        history = [iters]
    else
        throw(ArgumentError("Unknown method: $method"))
    end

    β = solution[1:p]
    u = solution[(p+1):end]

    return (β = β, u = u, iterations = length(history))
end

# =============================================================================
# Prediction Error Variance (PEV)
# =============================================================================

"""
    compute_pev(mme::NamedTuple, σ²_e::Real) -> NamedTuple

Compute Prediction Error Variance from MME inverse.

PEV measures the uncertainty in BLUP predictions:
    PEV(û) = Var(û - u) = C²²_inv × σ²_e

# Arguments
- `mme`: MME with solved C_inv
- `σ²_e`: Residual variance

# Returns
Named tuple with:
- `pev_β`: PEV for fixed effects
- `pev_u`: PEV for random effects
- `se_β`: Standard errors for β
- `se_u`: Standard errors for u
"""
function compute_pev(mme::NamedTuple, σ²_e::Real)
    C_inv = mme.C_inv
    p = mme.p

    if isnothing(C_inv)
        error("C_inv not available. Solve MME with method=:direct to compute PEV.")
    end

    # Extract blocks
    C11_inv = C_inv[1:p, 1:p]
    C22_inv = C_inv[(p+1):end, (p+1):end]

    pev_β = σ²_e * diag(C11_inv)
    pev_u = σ²_e * diag(C22_inv)

    se_β = sqrt.(pev_β)
    se_u = sqrt.(pev_u)

    return (pev_β = pev_β, pev_u = pev_u, se_β = se_β, se_u = se_u)
end

"""
    pev_approximate(Z::AbstractMatrix, A_inv::AbstractMatrix,
                    λ::Real, σ²_e::Real) -> Vector

Approximate PEV without computing full C⁻¹.

Uses the approximation:
    PEV_i ≈ σ²_e / (n_i + λ × A⁻¹_ii)

where n_i is the number of records for animal i.

This is fast but approximate; use full C⁻¹ for accurate PEV.
"""
function pev_approximate(Z::AbstractMatrix{T}, A_inv::AbstractMatrix{T},
                         λ::Real, σ²_e::Real) where T<:Real
    q = size(Z, 2)

    # Count records per random effect
    n_records = vec(sum(Z, dims=1))

    # Diagonal of A⁻¹
    A_inv_diag = diag(A_inv)

    pev = σ²_e ./ (n_records .+ λ .* A_inv_diag)

    return pev
end

# =============================================================================
# Henderson's Rules for A⁻¹
# =============================================================================

"""
    henderson_rules_A_inverse(pedigree::Pedigree) -> SparseMatrixCSC

Compute A⁻¹ using Henderson's rules (1976).

Henderson showed that A⁻¹ can be computed directly from pedigree without
forming A first, using simple recursive rules.

# Henderson's Rules
For individual i with sire s and dam d:
- Add to (i,i): aᵢᵢ = α
- Add to (s,s): aₛₛ = α/4
- Add to (d,d): aₐₐ = α/4
- Add to (i,s), (s,i): aᵢₛ = -α/2
- Add to (i,d), (d,i): aᵢₐ = -α/2
- Add to (s,d), (d,s): aₛₐ = α/4

where α = 4/(2 - Fₛ - Fₐ) and F is inbreeding coefficient.

# Arguments
- `pedigree`: Pedigree object with id, sire, dam

# Returns
Sparse A⁻¹ matrix

# Reference
Henderson (1976); Mrode (2014), Chapter 2
"""
function henderson_rules_A_inverse(pedigree::Pedigree)
    n = pedigree.n
    F = pedigree.inbreeding

    # Build sparse A⁻¹
    I_idx = Int[]
    J_idx = Int[]
    V = Float64[]

    id_to_idx = Dict(pedigree.id[i] => i for i in 1:n)

    for i in 1:n
        s_id = pedigree.sire[i]
        d_id = pedigree.dam[i]

        # Get indices (0 if unknown parent)
        s = isnothing(s_id) ? 0 : get(id_to_idx, s_id, 0)
        d = isnothing(d_id) ? 0 : get(id_to_idx, d_id, 0)

        # Compute α
        F_s = s > 0 ? F[s] : 0.0
        F_d = d > 0 ? F[d] : 0.0

        if s > 0 && d > 0
            # Both parents known
            α = 4.0 / (2.0 - F_s - F_d)
        elseif s > 0 || d > 0
            # One parent known
            α = 4.0 / 3.0
        else
            # Both parents unknown
            α = 1.0
        end

        # Add contributions using Henderson's rules
        # (i,i)
        push!(I_idx, i); push!(J_idx, i); push!(V, α)

        if s > 0
            # (s,s)
            push!(I_idx, s); push!(J_idx, s); push!(V, α/4)
            # (i,s) and (s,i)
            push!(I_idx, i); push!(J_idx, s); push!(V, -α/2)
            push!(I_idx, s); push!(J_idx, i); push!(V, -α/2)
        end

        if d > 0
            # (d,d)
            push!(I_idx, d); push!(J_idx, d); push!(V, α/4)
            # (i,d) and (d,i)
            push!(I_idx, i); push!(J_idx, d); push!(V, -α/2)
            push!(I_idx, d); push!(J_idx, i); push!(V, -α/2)
        end

        if s > 0 && d > 0
            # (s,d) and (d,s)
            push!(I_idx, s); push!(J_idx, d); push!(V, α/4)
            push!(I_idx, d); push!(J_idx, s); push!(V, α/4)
        end
    end

    # Combine duplicate entries
    A_inv = sparse(I_idx, J_idx, V, n, n)

    return A_inv
end

"""
    quaas_pollak_transform(X, Z, y, A_inv, λ) -> NamedTuple

Apply Quaas & Pollak (1980) transformation for efficient MME solution.

For animal model with Z = I, transforms the system to be more amenable
to iterative solution methods.
"""
function quaas_pollak_transform(X::AbstractMatrix{T}, y::AbstractVector{T},
                                 A_inv::AbstractMatrix{T}, λ::Real) where T<:Real
    n = length(y)
    p = size(X, 2)

    # Transformed system for Z = I case
    # (X'X + I + λA⁻¹)s = X'y + y

    coef = X' * X + Matrix{T}(I, n, n) + λ * A_inv
    rhs = X' * y + y

    return (C = coef, rhs = rhs, p = p, n = n)
end
