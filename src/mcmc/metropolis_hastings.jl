# =============================================================================
# metropolis_hastings.jl - Metropolis-Hastings Algorithm
# =============================================================================
#
# Metropolis-Hastings is a general MCMC algorithm for sampling from
# distributions when direct sampling is not possible.
#
# Author: StatisticalLearningGenetics Development Team
# Reference: Sorensen & Gianola (2002), Chapter 11
# =============================================================================

using Random
using Statistics
using LinearAlgebra

# =============================================================================
# Generic Metropolis-Hastings
# =============================================================================

"""
    metropolis_hastings(log_target::Function, proposal::Function,
                        initial::AbstractVector;
                        niter::Int=10000, burnin::Int=1000, thin::Int=1,
                        rng::AbstractRNG=Random.GLOBAL_RNG) -> MCMCChain

Generic Metropolis-Hastings sampler.

# Arguments
- `log_target`: Function computing log of target density (up to constant)
- `proposal`: Function generating proposals given current state
- `initial`: Initial parameter vector
- `niter`, `burnin`, `thin`: MCMC parameters

# Returns
MCMCChain with samples

# Example
```julia
# Sample from N(0, 1) using random walk
log_target(x) = -0.5 * x[1]^2
proposal(x, rng) = x + 0.5 * randn(rng, 1)

chain = metropolis_hastings(log_target, proposal, [0.0], niter=10000)
```
"""
function metropolis_hastings(log_target::Function, proposal::Function,
                             initial::AbstractVector{T};
                             niter::Int=10000, burnin::Int=1000, thin::Int=1,
                             rng::AbstractRNG=Random.GLOBAL_RNG,
                             verbose::Bool=true) where T<:Real

    p = length(initial)
    n_stored = div(niter - burnin, thin)

    samples = Matrix{T}(undef, n_stored, p)
    loglik = Vector{T}(undef, n_stored)

    current = copy(initial)
    log_current = log_target(current)

    n_accept = 0
    sample_idx = 0

    for iter in 1:niter
        # Propose
        proposed = proposal(current, rng)
        log_proposed = log_target(proposed)

        # Accept/reject
        log_α = log_proposed - log_current

        if log(rand(rng)) < log_α
            current = proposed
            log_current = log_proposed
            n_accept += 1
        end

        # Store
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            samples[sample_idx, :] = current
            loglik[sample_idx] = log_current
        end
    end

    acceptance_rate = n_accept / niter

    param_names = [Symbol("θ_$j") for j in 1:p]

    return MCMCChain(samples, param_names, niter, burnin, thin,
                     acceptance_rate, loglik)
end

"""
    random_walk_mh(log_target::Function, initial::AbstractVector;
                   step_size::Real=1.0,
                   niter::Int=10000, burnin::Int=1000, thin::Int=1,
                   rng::AbstractRNG=Random.GLOBAL_RNG) -> MCMCChain

Random walk Metropolis-Hastings.

Proposal: θ' = θ + ε where ε ~ N(0, step_size² I)
"""
function random_walk_mh(log_target::Function, initial::AbstractVector{T};
                        step_size::Real=1.0,
                        niter::Int=10000, burnin::Int=1000, thin::Int=1,
                        rng::AbstractRNG=Random.GLOBAL_RNG) where T<:Real

    p = length(initial)
    proposal(x, rng) = x + step_size * randn(rng, p)

    return metropolis_hastings(log_target, proposal, initial,
                               niter=niter, burnin=burnin, thin=thin,
                               rng=rng)
end

"""
    adaptive_mh(log_target::Function, initial::AbstractVector;
                target_acceptance::Real=0.234,
                adapt_interval::Int=100,
                niter::Int=10000, burnin::Int=1000, thin::Int=1,
                rng::AbstractRNG=Random.GLOBAL_RNG) -> MCMCChain

Adaptive Metropolis-Hastings with automatic step size tuning.

Adjusts proposal scale to achieve target acceptance rate (optimal ≈ 0.234
for high-dimensional problems, ≈ 0.44 for 1D).
"""
function adaptive_mh(log_target::Function, initial::AbstractVector{T};
                     target_acceptance::Real=0.234,
                     adapt_interval::Int=100,
                     niter::Int=10000, burnin::Int=1000, thin::Int=1,
                     rng::AbstractRNG=Random.GLOBAL_RNG) where T<:Real

    p = length(initial)
    n_stored = div(niter - burnin, thin)

    samples = Matrix{T}(undef, n_stored, p)
    loglik = Vector{T}(undef, n_stored)

    current = copy(initial)
    log_current = log_target(current)

    step_size = 2.38 / sqrt(p)  # Initial scale (Roberts & Rosenthal)

    n_accept = 0
    n_accept_interval = 0
    sample_idx = 0

    for iter in 1:niter
        # Propose
        proposed = current + step_size * randn(rng, p)
        log_proposed = log_target(proposed)

        # Accept/reject
        log_α = log_proposed - log_current

        if log(rand(rng)) < log_α
            current = proposed
            log_current = log_proposed
            n_accept += 1
            n_accept_interval += 1
        end

        # Adapt step size
        if iter % adapt_interval == 0 && iter <= burnin
            rate = n_accept_interval / adapt_interval
            # Adjust step size
            if rate > target_acceptance
                step_size *= 1.1
            else
                step_size *= 0.9
            end
            n_accept_interval = 0
        end

        # Store
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            samples[sample_idx, :] = current
            loglik[sample_idx] = log_current
        end
    end

    acceptance_rate = n_accept / niter
    param_names = [Symbol("θ_$j") for j in 1:p]

    return MCMCChain(samples, param_names, niter, burnin, thin,
                     acceptance_rate, loglik)
end

"""
    independent_mh(log_target::Function, proposal_sampler::Function,
                   log_proposal::Function, initial::AbstractVector;
                   niter::Int=10000, burnin::Int=1000, thin::Int=1,
                   rng::AbstractRNG=Random.GLOBAL_RNG) -> MCMCChain

Independent Metropolis-Hastings where proposals are independent of current state.

# Arguments
- `log_target`: Log target density
- `proposal_sampler`: Function to sample from proposal
- `log_proposal`: Log proposal density
- `initial`: Initial state
"""
function independent_mh(log_target::Function, proposal_sampler::Function,
                        log_proposal::Function, initial::AbstractVector{T};
                        niter::Int=10000, burnin::Int=1000, thin::Int=1,
                        rng::AbstractRNG=Random.GLOBAL_RNG) where T<:Real

    p = length(initial)
    n_stored = div(niter - burnin, thin)

    samples = Matrix{T}(undef, n_stored, p)
    loglik = Vector{T}(undef, n_stored)

    current = copy(initial)
    log_target_current = log_target(current)
    log_proposal_current = log_proposal(current)

    n_accept = 0
    sample_idx = 0

    for iter in 1:niter
        # Propose independently
        proposed = proposal_sampler(rng)
        log_target_proposed = log_target(proposed)
        log_proposal_proposed = log_proposal(proposed)

        # MH ratio for independent proposal
        log_α = (log_target_proposed - log_target_current) +
                (log_proposal_current - log_proposal_proposed)

        if log(rand(rng)) < log_α
            current = proposed
            log_target_current = log_target_proposed
            log_proposal_current = log_proposal_proposed
            n_accept += 1
        end

        # Store
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            samples[sample_idx, :] = current
            loglik[sample_idx] = log_target_current
        end
    end

    acceptance_rate = n_accept / niter
    param_names = [Symbol("θ_$j") for j in 1:p]

    return MCMCChain(samples, param_names, niter, burnin, thin,
                     acceptance_rate, loglik)
end
