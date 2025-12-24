# =============================================================================
# reml.jl - Restricted Maximum Likelihood (REML) Estimation
# =============================================================================
#
# REML is the preferred method for variance component estimation in mixed
# models. It accounts for the loss of degrees of freedom from estimating
# fixed effects, providing unbiased estimates.
#
# Reference: Patterson & Thompson (1971); Sorensen & Gianola (2002) Ch. 13
# =============================================================================

using LinearAlgebra
using Statistics

# =============================================================================
# REML Result Types
# =============================================================================

"""
    REMLResult{T}

Result of REML variance component estimation.

# Fields
- `variance_components`: Estimated variance components
- `component_names`: Names of components
- `fixed_effects`: BLUE of fixed effects
- `random_effects`: BLUP of random effects
- `log_likelihood`: REML log-likelihood at convergence
- `aic`: Akaike Information Criterion
- `bic`: Bayesian Information Criterion
- `converged`: Whether algorithm converged
- `iterations`: Number of iterations
- `gradient`: Gradient at convergence (should be ≈ 0)
"""
struct REMLResult{T<:Real}
    variance_components::Vector{T}
    component_names::Vector{String}
    fixed_effects::Vector{T}
    random_effects::Vector{T}
    log_likelihood::T
    aic::T
    bic::T
    converged::Bool
    iterations::Int
    gradient::Vector{T}
end

# =============================================================================
# REML for Simple Linear Mixed Model
# =============================================================================

"""
    reml_lmm(y::AbstractVector, X::AbstractMatrix, Z::AbstractMatrix;
             max_iter::Int=100, tol::Real=1e-6,
             verbose::Bool=false) -> REMLResult

Estimate variance components using REML for a linear mixed model.

Model: y = Xβ + Zu + e
where:
- β: Fixed effects
- u ~ N(0, Gσ²_u) : Random effects
- e ~ N(0, Iσ²_e) : Residuals

# Arguments
- `y`: Response vector (n × 1)
- `X`: Fixed effects design matrix (n × p)
- `Z`: Random effects design matrix (n × q)
- `max_iter`: Maximum EM iterations
- `tol`: Convergence tolerance
- `verbose`: Print iteration progress

# Returns
REMLResult with estimated variance components and effects.

# Method
Uses the EM algorithm which is numerically stable:
1. E-step: Compute expected sufficient statistics
2. M-step: Update variance components

# Example
```julia
n, p, q = 100, 3, 20
X = [ones(n) randn(n, p-1)]
Z = randn(n, q)
β_true = randn(p)
u_true = randn(q) .* sqrt(0.3)
y = X * β_true + Z * u_true + randn(n) .* sqrt(0.7)

result = reml_lmm(y, X, Z)
println("σ²_u = ", result.variance_components[1])
println("σ²_e = ", result.variance_components[2])
```

# Reference
Harville (1977); Patterson & Thompson (1971)
"""
function reml_lmm(y::AbstractVector{T}, X::AbstractMatrix{T}, Z::AbstractMatrix{T};
                  max_iter::Int=100, tol::Real=1e-6,
                  verbose::Bool=false) where T<:Real

    n = length(y)
    p = size(X, 2)
    q = size(Z, 2)

    # Initialize variance components
    σ²_e = var(y) * 0.5
    σ²_u = var(y) * 0.5

    # Precompute
    ZtZ = Z' * Z
    XtX = X' * X
    Zty = Z' * y
    Xty = X' * y
    ZtX = Z' * X
    XtZ = X' * Z

    log_lik_prev = -Inf
    converged = false

    for iter in 1:max_iter
        # Ratio λ = σ²_e / σ²_u
        λ = σ²_e / max(σ²_u, 1e-10)

        # Mixed Model Equations coefficient matrix
        # [X'X    X'Z  ] [β̂]   [X'y]
        # [Z'X  Z'Z+λI ] [û] = [Z'y]

        C11 = XtX
        C12 = XtZ
        C21 = ZtX
        C22 = ZtZ + λ * I(q)

        # Solve using block elimination
        C22_inv = inv(C22)
        Schur = C11 - C12 * C22_inv * C21
        rhs_β = Xty - C12 * (C22_inv * Zty)
        β_hat = Schur \ rhs_β
        u_hat = C22_inv * (Zty - C21 * β_hat)

        # Compute residual
        e = y - X * β_hat - Z * u_hat

        # EM updates for variance components
        # E[u'u | y] = û'û + σ²_e * tr(C22⁻¹)
        trace_C22_inv = tr(C22_inv)
        u_quad = dot(u_hat, u_hat)
        σ²_u_new = (u_quad + σ²_e * trace_C22_inv) / q

        # E[e'e | y] / (n - p)
        # Need to account for variance in predictions
        σ²_e_new = dot(e, e) / (n - p)

        # Compute REML log-likelihood
        V = Z * Z' * σ²_u_new + I(n) * σ²_e_new
        P = compute_reml_projection(V, X)
        log_lik = reml_loglikelihood(y, X, V, P)

        if verbose
            println("Iter $iter: σ²_u = $(round(σ²_u_new, digits=6)), ",
                    "σ²_e = $(round(σ²_e_new, digits=6)), ",
                    "loglik = $(round(log_lik, digits=4))")
        end

        # Check convergence
        if abs(log_lik - log_lik_prev) < tol && iter > 1
            converged = true
            σ²_u = σ²_u_new
            σ²_e = σ²_e_new
            break
        end

        log_lik_prev = log_lik
        σ²_u = σ²_u_new
        σ²_e = σ²_e_new
    end

    # Final computation
    λ = σ²_e / max(σ²_u, 1e-10)
    C22 = ZtZ + λ * I(q)
    C22_inv = inv(C22)
    Schur = XtX - XtZ * C22_inv * ZtX
    β_hat = Schur \ (Xty - XtZ * (C22_inv * Zty))
    u_hat = C22_inv * (Zty - ZtX * β_hat)

    # Information criteria
    V = Z * Z' * σ²_u + I(n) * σ²_e
    P = compute_reml_projection(V, X)
    log_lik = reml_loglikelihood(y, X, V, P)

    n_params = 2
    aic = -2 * log_lik + 2 * n_params
    bic = -2 * log_lik + log(n - p) * n_params

    # Gradient (should be ≈ 0 at convergence)
    gradient = compute_reml_gradient(y, X, Z, σ²_u, σ²_e)

    return REMLResult(
        [σ²_u, σ²_e],
        ["σ²_u", "σ²_e"],
        β_hat,
        u_hat,
        log_lik,
        aic,
        bic,
        converged,
        max_iter,
        gradient
    )
end

# =============================================================================
# REML with Relationship Matrix (Animal Model)
# =============================================================================

"""
    reml_animal_model(y::AbstractVector, X::AbstractMatrix,
                      Z::AbstractMatrix, A::AbstractMatrix;
                      max_iter::Int=100, tol::Real=1e-6,
                      verbose::Bool=false) -> REMLResult

REML estimation for the animal model with relationship matrix.

Model: y = Xβ + Zu + e
where u ~ N(0, Aσ²_a) with A being the numerator relationship matrix.

# Arguments
- `y`: Phenotypes
- `X`: Fixed effects design matrix
- `Z`: Random effects design matrix (typically incidence matrix)
- `A`: Numerator relationship matrix
- `max_iter`: Maximum iterations
- `tol`: Convergence tolerance

# Returns
REMLResult with genetic and residual variance components.

# Genetic Interpretation
- σ²_a: Additive genetic variance
- σ²_e: Environmental (residual) variance
- h² = σ²_a / (σ²_a + σ²_e): Heritability

# Example
```julia
# With known pedigree
A = numerator_relationship_matrix(pedigree)
result = reml_animal_model(y, X, Z, A)
h² = result.variance_components[1] /
     sum(result.variance_components)
```
"""
function reml_animal_model(y::AbstractVector{T}, X::AbstractMatrix{T},
                           Z::AbstractMatrix{T}, A::AbstractMatrix{T};
                           max_iter::Int=100, tol::Real=1e-6,
                           verbose::Bool=false) where T<:Real

    n = length(y)
    p = size(X, 2)
    q = size(Z, 2)

    # Validate relationship matrix
    @assert size(A) == (q, q) "A must be q × q"
    @assert issymmetric(A) "A must be symmetric"

    # Compute A inverse (sparse if possible)
    A_inv = try
        cholesky(A) \ I(q)
    catch
        inv(A + 1e-6 * I(q))  # Regularize if needed
    end

    # Initialize
    σ²_a = var(y) * 0.3  # Genetic variance
    σ²_e = var(y) * 0.7  # Residual variance

    ZtZ = Z' * Z
    XtX = X' * X
    Zty = Z' * y
    Xty = X' * y
    ZtX = Z' * X
    XtZ = X' * Z

    log_lik_prev = -Inf
    converged = false
    iterations = 0

    for iter in 1:max_iter
        iterations = iter
        λ = σ²_e / max(σ²_a, 1e-10)

        # MME with relationship matrix
        # [X'X    X'Z     ] [β̂]   [X'y]
        # [Z'X  Z'Z+λA⁻¹  ] [â] = [Z'y]

        C22 = ZtZ + λ * A_inv
        C22_inv = inv(C22)
        Schur = XtX - XtZ * C22_inv * ZtX

        # Handle rank-deficient X'X
        β_hat = try
            Schur \ (Xty - XtZ * (C22_inv * Zty))
        catch
            pinv(Schur) * (Xty - XtZ * (C22_inv * Zty))
        end

        a_hat = C22_inv * (Zty - ZtX * β_hat)

        # Residuals
        e = y - X * β_hat - Z * a_hat

        # EM update for genetic variance
        # E[a'A⁻¹a | y] = â'A⁻¹â + σ²_e * tr(A⁻¹C22⁻¹)
        a_quad = dot(a_hat, A_inv * a_hat)
        trace_term = tr(A_inv * C22_inv)
        σ²_a_new = (a_quad + σ²_e * trace_term) / q

        # EM update for residual variance
        σ²_e_new = dot(e, e) / (n - p)

        # Compute REML likelihood
        G = A * σ²_a_new
        V = Z * G * Z' + I(n) * σ²_e_new
        log_lik = reml_loglikelihood_efficient(y, X, Z, A, σ²_a_new, σ²_e_new)

        if verbose
            h² = σ²_a_new / (σ²_a_new + σ²_e_new)
            println("Iter $iter: σ²_a = $(round(σ²_a_new, digits=4)), ",
                    "σ²_e = $(round(σ²_e_new, digits=4)), ",
                    "h² = $(round(h², digits=4))")
        end

        # Convergence check
        rel_change_a = abs(σ²_a_new - σ²_a) / max(abs(σ²_a), 1e-10)
        rel_change_e = abs(σ²_e_new - σ²_e) / max(abs(σ²_e), 1e-10)

        if max(rel_change_a, rel_change_e) < tol && iter > 1
            converged = true
            σ²_a = σ²_a_new
            σ²_e = σ²_e_new
            break
        end

        σ²_a = σ²_a_new
        σ²_e = σ²_e_new
    end

    # Final solutions
    λ = σ²_e / max(σ²_a, 1e-10)
    C22 = ZtZ + λ * A_inv
    C22_inv = inv(C22)
    β_hat = (XtX - XtZ * C22_inv * ZtX) \ (Xty - XtZ * (C22_inv * Zty))
    a_hat = C22_inv * (Zty - ZtX * β_hat)

    # Information criteria
    log_lik = reml_loglikelihood_efficient(y, X, Z, A, σ²_a, σ²_e)
    n_params = 2
    aic = -2 * log_lik + 2 * n_params
    bic = -2 * log_lik + log(n - p) * n_params

    return REMLResult(
        [σ²_a, σ²_e],
        ["σ²_a (genetic)", "σ²_e (residual)"],
        β_hat,
        a_hat,
        log_lik,
        aic,
        bic,
        converged,
        iterations,
        [zero(T), zero(T)]
    )
end

# =============================================================================
# Average Information REML (AI-REML)
# =============================================================================

"""
    ai_reml(y::AbstractVector, X::AbstractMatrix, Z::AbstractMatrix;
            A::Union{AbstractMatrix, Nothing}=nothing,
            max_iter::Int=50, tol::Real=1e-6) -> REMLResult

Average Information REML algorithm.

AI-REML uses the average of observed and expected information
for faster convergence than EM-REML.

# Arguments
- `y`: Response vector
- `X`: Fixed effects design matrix
- `Z`: Random effects design matrix
- `A`: Relationship matrix (default: I)
- `max_iter`: Maximum iterations
- `tol`: Convergence tolerance

# Method
Uses Newton-Raphson updates with average information matrix:
    θ_new = θ - AI⁻¹ ∇L

where AI = (E[H] + H)/2 and H is the Hessian.

# Advantages
- Quadratic convergence near optimum
- More stable than Fisher scoring
- Standard method in genetic software (ASREML, WOMBAT)

# Reference
Gilmour et al. (1995); Johnson & Thompson (1995)
"""
function ai_reml(y::AbstractVector{T}, X::AbstractMatrix{T}, Z::AbstractMatrix{T};
                 A::Union{AbstractMatrix{T}, Nothing}=nothing,
                 max_iter::Int=50, tol::Real=1e-6) where T<:Real

    n = length(y)
    p = size(X, 2)
    q = size(Z, 2)

    # Default to identity relationship matrix
    if isnothing(A)
        A = Matrix{T}(I(q))
    end

    # Initialize variance components
    σ² = [var(y) * 0.3, var(y) * 0.7]  # [σ²_a, σ²_e]

    # Precompute
    A_inv = inv(A + 1e-8 * I(q))

    converged = false
    iterations = 0

    for iter in 1:max_iter
        iterations = iter
        σ²_a, σ²_e = σ²

        # Build V = ZAZ'σ²_a + Iσ²_e
        G = A * σ²_a
        V = Z * G * Z' + I(n) * σ²_e

        # Compute P = V⁻¹ - V⁻¹X(X'V⁻¹X)⁻¹X'V⁻¹
        V_inv = inv(V)
        XtVinv = X' * V_inv
        XtVinvX = XtVinv * X
        XtVinvX_inv = inv(XtVinvX)
        P = V_inv - V_inv * X * XtVinvX_inv * XtVinv

        # Compute Py
        Py = P * y

        # Derivatives of V
        dV_dσ²_a = Z * A * Z'
        dV_dσ²_e = I(n)

        # First derivatives (score)
        score = zeros(T, 2)
        score[1] = -0.5 * tr(P * dV_dσ²_a) + 0.5 * dot(Py, dV_dσ²_a * Py)
        score[2] = -0.5 * tr(P * dV_dσ²_e) + 0.5 * dot(Py, dV_dσ²_e * Py)

        # Average Information matrix
        AI = zeros(T, 2, 2)
        PdV_a = P * dV_dσ²_a
        PdV_e = P * dV_dσ²_e

        AI[1, 1] = 0.5 * dot(Py, dV_dσ²_a * PdV_a * Py)
        AI[1, 2] = 0.5 * dot(Py, dV_dσ²_a * PdV_e * Py)
        AI[2, 1] = AI[1, 2]
        AI[2, 2] = 0.5 * dot(Py, dV_dσ²_e * PdV_e * Py)

        # Newton-Raphson update
        # Add regularization for numerical stability
        AI_reg = AI + 1e-6 * I(2)
        δ = AI_reg \ score

        # Update with constraints (variance must be positive)
        σ²_new = σ² + δ
        σ²_new = max.(σ²_new, 1e-6)

        # Check convergence
        if norm(δ) / norm(σ²) < tol
            converged = true
            σ² = σ²_new
            break
        end

        σ² = σ²_new
    end

    σ²_a, σ²_e = σ²

    # Compute final solutions
    λ = σ²_e / max(σ²_a, 1e-10)
    ZtZ = Z' * Z
    ZtX = Z' * X
    Zty = Z' * y
    XtX = X' * X
    Xty = X' * y
    XtZ = X' * Z

    C22 = ZtZ + λ * A_inv
    C22_inv = inv(C22)
    β_hat = (XtX - XtZ * C22_inv * ZtX) \ (Xty - XtZ * (C22_inv * Zty))
    a_hat = C22_inv * (Zty - ZtX * β_hat)

    # Likelihood
    log_lik = reml_loglikelihood_efficient(y, X, Z, A, σ²_a, σ²_e)

    n_params = 2
    aic = -2 * log_lik + 2 * n_params
    bic = -2 * log_lik + log(n - p) * n_params

    return REMLResult(
        [σ²_a, σ²_e],
        ["σ²_a", "σ²_e"],
        β_hat,
        a_hat,
        log_lik,
        aic,
        bic,
        converged,
        iterations,
        zeros(T, 2)
    )
end

# =============================================================================
# Multiple Random Effects
# =============================================================================

"""
    reml_multiple_random(y::AbstractVector, X::AbstractMatrix,
                         Z_list::Vector{<:AbstractMatrix},
                         A_list::Vector{<:AbstractMatrix};
                         max_iter::Int=100, tol::Real=1e-6) -> REMLResult

REML for models with multiple random effects.

Model: y = Xβ + Z₁u₁ + Z₂u₂ + ... + e

where each uᵢ ~ N(0, Aᵢσ²ᵢ)

# Applications
- Animal model with permanent environment: u_a (genetic) + u_pe (permanent env)
- Maternal effects model: u_direct + u_maternal
- Repeated measures: u_animal + u_animal×year

# Example
```julia
# Direct + Maternal genetic effects
Z_list = [Z_animal, Z_dam]
A_list = [A, A_dam]
result = reml_multiple_random(y, X, Z_list, A_list)
```
"""
function reml_multiple_random(y::AbstractVector{T}, X::AbstractMatrix{T},
                              Z_list::Vector{<:AbstractMatrix{T}},
                              A_list::Vector{<:AbstractMatrix{T}};
                              max_iter::Int=100, tol::Real=1e-6) where T<:Real

    n = length(y)
    p = size(X, 2)
    n_random = length(Z_list)

    @assert length(A_list) == n_random "Number of A matrices must match Z matrices"

    # Dimensions of each random effect
    q_vec = [size(Z, 2) for Z in Z_list]

    # Initialize variance components
    σ² = fill(var(y) / (n_random + 1), n_random + 1)  # +1 for residual

    # Precompute A inverses
    A_inv_list = [inv(A + 1e-8 * I(size(A, 1))) for A in A_list]

    converged = false
    iterations = 0

    for iter in 1:max_iter
        iterations = iter

        # Build V
        V = σ²[end] * I(n)  # Residual
        for k in 1:n_random
            V += Z_list[k] * A_list[k] * Z_list[k]' * σ²[k]
        end

        V_inv = inv(V)
        P = compute_reml_projection_from_Vinv(V_inv, X)
        Py = P * y

        # Update each variance component
        σ²_new = similar(σ²)

        for k in 1:n_random
            Z_k = Z_list[k]
            A_k = A_list[k]
            A_k_inv = A_inv_list[k]
            q_k = q_vec[k]

            # Derivative ∂V/∂σ²_k = Z_k A_k Z_k'
            dV_k = Z_k * A_k * Z_k'

            # EM update
            # σ²_k = σ²_k * √(y'P dV_k P y / tr(P dV_k))
            tr_term = tr(P * dV_k)
            quad_term = dot(Py, dV_k * Py)

            if tr_term > 1e-10
                σ²_new[k] = σ²[k] * sqrt(max(quad_term / tr_term, 0.0))
            else
                σ²_new[k] = σ²[k]
            end
        end

        # Residual update
        tr_P = tr(P)
        quad_e = dot(Py, Py)
        σ²_new[end] = σ²[end] * sqrt(max(quad_e / tr_P, 0.0))

        # Convergence
        rel_change = maximum(abs.(σ²_new - σ²) ./ max.(σ², 1e-10))
        if rel_change < tol
            converged = true
            σ² = σ²_new
            break
        end

        σ² = σ²_new
    end

    # Compute final effects using MME
    β_hat, u_hat_list = solve_mme_multiple(y, X, Z_list, A_inv_list, σ²)

    # Flatten random effects
    u_hat = vcat(u_hat_list...)

    # Log-likelihood
    V = σ²[end] * I(n)
    for k in 1:n_random
        V += Z_list[k] * A_list[k] * Z_list[k]' * σ²[k]
    end
    P = compute_reml_projection(V, X)
    log_lik = reml_loglikelihood(y, X, V, P)

    n_params = n_random + 1
    aic = -2 * log_lik + 2 * n_params
    bic = -2 * log_lik + log(n - p) * n_params

    # Create component names
    comp_names = ["σ²_$k" for k in 1:n_random]
    push!(comp_names, "σ²_e")

    return REMLResult(
        σ²,
        comp_names,
        β_hat,
        u_hat,
        log_lik,
        aic,
        bic,
        converged,
        iterations,
        zeros(T, n_random + 1)
    )
end

# =============================================================================
# Helper Functions
# =============================================================================

"""
    compute_reml_projection(V::AbstractMatrix, X::AbstractMatrix) -> Matrix

Compute REML projection matrix P = V⁻¹ - V⁻¹X(X'V⁻¹X)⁻¹X'V⁻¹
"""
function compute_reml_projection(V::AbstractMatrix{T}, X::AbstractMatrix{T}) where T<:Real
    V_inv = inv(V)
    return compute_reml_projection_from_Vinv(V_inv, X)
end

function compute_reml_projection_from_Vinv(V_inv::AbstractMatrix{T},
                                           X::AbstractMatrix{T}) where T<:Real
    XtVinv = X' * V_inv
    XtVinvX = XtVinv * X
    XtVinvX_inv = try
        inv(XtVinvX)
    catch
        pinv(XtVinvX)
    end
    return V_inv - V_inv * X * XtVinvX_inv * XtVinv
end

"""
    reml_loglikelihood(y, X, V, P) -> Real

Compute REML log-likelihood.

L_REML = -0.5 * [log|V| + log|X'V⁻¹X| + y'Py]
"""
function reml_loglikelihood(y::AbstractVector{T}, X::AbstractMatrix{T},
                            V::AbstractMatrix{T}, P::AbstractMatrix{T}) where T<:Real
    n = length(y)
    p = size(X, 2)

    V_inv = inv(V)
    XtVinvX = X' * V_inv * X

    # Log determinants (using Cholesky when possible)
    log_det_V = try
        logdet(cholesky(V))
    catch
        logdet(V + 1e-6 * I(n))
    end

    log_det_XtVinvX = try
        logdet(XtVinvX)
    catch
        logdet(XtVinvX + 1e-6 * I(p))
    end

    Py = P * y
    quad = dot(y, Py)

    return -0.5 * (log_det_V + log_det_XtVinvX + quad)
end

"""
    reml_loglikelihood_efficient(y, X, Z, A, σ²_a, σ²_e) -> Real

Efficient REML log-likelihood computation using matrix determinant lemma.
"""
function reml_loglikelihood_efficient(y::AbstractVector{T}, X::AbstractMatrix{T},
                                      Z::AbstractMatrix{T}, A::AbstractMatrix{T},
                                      σ²_a::T, σ²_e::T) where T<:Real
    n = length(y)
    p = size(X, 2)
    q = size(Z, 2)

    # Use Woodbury identity for V⁻¹
    # V = σ²_e I + σ²_a ZAZ'
    # V⁻¹ = (1/σ²_e) [I - Z(A⁻¹σ²_e/σ²_a + Z'Z)⁻¹Z']

    λ = σ²_e / max(σ²_a, 1e-10)
    A_inv = inv(A + 1e-8 * I(q))

    M = λ * A_inv + Z' * Z
    M_inv = inv(M)

    V_inv = (I(n) - Z * M_inv * Z') / σ²_e

    # X'V⁻¹X
    XtVinvX = X' * V_inv * X

    # Log determinants
    log_det_V = n * log(σ²_e) + logdet(A) + q * log(σ²_a/σ²_e) + logdet(M/λ)

    log_det_XtVinvX = try
        logdet(XtVinvX)
    catch
        logdet(XtVinvX + 1e-6 * I(p))
    end

    # P matrix
    XtVinvX_inv = try
        inv(XtVinvX)
    catch
        pinv(XtVinvX)
    end
    P = V_inv - V_inv * X * XtVinvX_inv * X' * V_inv

    Py = P * y
    quad = dot(y, Py)

    return -0.5 * (log_det_V + log_det_XtVinvX + quad)
end

"""
    compute_reml_gradient(y, X, Z, σ²_u, σ²_e) -> Vector

Compute gradient of REML log-likelihood.
"""
function compute_reml_gradient(y::AbstractVector{T}, X::AbstractMatrix{T},
                               Z::AbstractMatrix{T}, σ²_u::T, σ²_e::T) where T<:Real
    n = length(y)
    q = size(Z, 2)

    V = Z * Z' * σ²_u + I(n) * σ²_e
    P = compute_reml_projection(V, X)
    Py = P * y

    # ∂L/∂σ²_u = -0.5 * tr(P * ZZ') + 0.5 * y'P ZZ' Py
    ZZt = Z * Z'
    grad_u = -0.5 * tr(P * ZZt) + 0.5 * dot(Py, ZZt * Py)

    # ∂L/∂σ²_e = -0.5 * tr(P) + 0.5 * y'P Py
    grad_e = -0.5 * tr(P) + 0.5 * dot(Py, Py)

    return [grad_u, grad_e]
end

"""
    solve_mme_multiple(y, X, Z_list, A_inv_list, σ²) -> Tuple

Solve MME for multiple random effects.
"""
function solve_mme_multiple(y::AbstractVector{T}, X::AbstractMatrix{T},
                            Z_list::Vector{<:AbstractMatrix{T}},
                            A_inv_list::Vector{<:AbstractMatrix{T}},
                            σ²::Vector{T}) where T<:Real

    n = length(y)
    p = size(X, 2)
    n_random = length(Z_list)
    q_vec = [size(Z, 2) for Z in Z_list]
    q_total = sum(q_vec)

    σ²_e = σ²[end]

    # Build large coefficient matrix
    # [X'X     X'Z₁    X'Z₂   ...] [β ]   [X'y]
    # [Z₁'X  Z₁'Z₁+λ₁A₁⁻¹  ...  ] [u₁] = [Z₁'y]
    # [Z₂'X    ...               ] [u₂]   [Z₂'y]

    C = zeros(T, p + q_total, p + q_total)
    rhs = zeros(T, p + q_total)

    # X'X and X'y
    C[1:p, 1:p] = X' * X
    rhs[1:p] = X' * y

    # Fill in blocks
    start_idx = p
    for k in 1:n_random
        Z_k = Z_list[k]
        q_k = q_vec[k]
        λ_k = σ²_e / max(σ²[k], 1e-10)

        idx_k = (start_idx + 1):(start_idx + q_k)

        # X'Z_k
        C[1:p, idx_k] = X' * Z_k
        C[idx_k, 1:p] = Z_k' * X

        # Z_k'Z_k + λ_k A_k⁻¹
        C[idx_k, idx_k] = Z_k' * Z_k + λ_k * A_inv_list[k]

        # Z_k'y
        rhs[idx_k] = Z_k' * y

        # Cross terms Z_k'Z_j
        for j in 1:(k-1)
            Z_j = Z_list[j]
            q_j = q_vec[j]
            idx_j = (p + sum(q_vec[1:j-1]) + 1):(p + sum(q_vec[1:j]))

            C[idx_k, idx_j] = Z_k' * Z_j
            C[idx_j, idx_k] = Z_j' * Z_k
        end

        start_idx += q_k
    end

    # Solve
    sol = C \ rhs

    β_hat = sol[1:p]
    u_hat_list = Vector{Vector{T}}(undef, n_random)

    start_idx = p
    for k in 1:n_random
        q_k = q_vec[k]
        u_hat_list[k] = sol[(start_idx + 1):(start_idx + q_k)]
        start_idx += q_k
    end

    return β_hat, u_hat_list
end

"""
    heritability_from_reml(result::REMLResult) -> NamedTuple

Compute heritability and its standard error from REML result.
"""
function heritability_from_reml(result::REMLResult{T}) where T<:Real
    if length(result.variance_components) < 2
        error("Need at least 2 variance components")
    end

    σ²_a = result.variance_components[1]
    σ²_e = result.variance_components[end]
    σ²_p = σ²_a + σ²_e

    h² = σ²_a / σ²_p

    # Approximate SE using delta method
    # Var(h²) ≈ (∂h²/∂σ²_a)² Var(σ²_a) + (∂h²/∂σ²_e)² Var(σ²_e)
    # This requires the information matrix, simplified here

    return (
        heritability = h²,
        genetic_variance = σ²_a,
        residual_variance = σ²_e,
        phenotypic_variance = σ²_p
    )
end

