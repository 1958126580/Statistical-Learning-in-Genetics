# =============================================================================
# relationship.jl - Genetic Relationship Matrices
# =============================================================================
#
# Relationship matrices quantify genetic similarities between individuals,
# forming the foundation of quantitative genetics and genetic evaluation.
#
# Types of relationship matrices:
# - A: Numerator Relationship Matrix (pedigree-based)
# - G: Genomic Relationship Matrix (marker-based)
# - H: Combined pedigree-genomic relationship matrix
#
# Author: StatisticalLearningGenetics Development Team
# Reference: Lynch & Walsh (1998); VanRaden (2008); Sorensen & Gianola (2019)
# =============================================================================

using LinearAlgebra
using Statistics
using SparseArrays

# =============================================================================
# Numerator Relationship Matrix (A Matrix)
# =============================================================================

"""
    numerator_relationship_matrix(pedigree::Pedigree) -> Matrix

Compute the numerator relationship matrix (A matrix) from pedigree.

The element Aᵢⱼ represents twice the coefficient of coancestry (kinship)
between individuals i and j, or equivalently, the expected proportion of
alleles identical by descent (IBD).

# Properties
- Aᵢᵢ = 1 + Fᵢ (diagonal = 1 + inbreeding coefficient)
- Aᵢⱼ = 2φᵢⱼ (off-diagonal = twice the kinship coefficient)
- A is symmetric and positive definite

# Common Values
- Parent-offspring: 0.5
- Full siblings: 0.5
- Half siblings: 0.25
- Grandparent-grandchild: 0.25
- Self (non-inbred): 1.0

# Arguments
- `pedigree`: Pedigree object with id, sire, dam

# Returns
n × n numerator relationship matrix

# Algorithm
Uses the tabular method (Henderson, 1976):
    Aᵢⱼ = (Aₛⱼ + Aₐⱼ) / 2

where s and d are parents of i (assuming j precedes i in pedigree).

# Example
```julia
ped = Pedigree(["A", "B", "C", "D"],
               [nothing, nothing, "A", "A"],
               [nothing, nothing, "B", "B"])
A = numerator_relationship_matrix(ped)
# A[3,4] = 0.5 (full siblings C and D)
```

# Reference
Henderson (1976); Mrode (2014), Chapter 2
"""
function numerator_relationship_matrix(pedigree::Pedigree)
    n = pedigree.n
    A = zeros(Float64, n, n)

    # Map IDs to indices
    id_to_idx = Dict(pedigree.id[i] => i for i in 1:n)

    # Tabular method - individuals must be ordered so parents precede offspring
    for i in 1:n
        # Diagonal element
        s_id = pedigree.sire[i]
        d_id = pedigree.dam[i]

        s = isnothing(s_id) ? 0 : get(id_to_idx, s_id, 0)
        d = isnothing(d_id) ? 0 : get(id_to_idx, d_id, 0)

        # Inbreeding coefficient of i
        if s > 0 && d > 0
            F_i = 0.5 * A[s, d]
        else
            F_i = 0.0
        end

        A[i, i] = 1.0 + F_i

        # Off-diagonal elements
        for j in 1:(i-1)
            if s > 0 && d > 0
                A[i, j] = 0.5 * (A[s, j] + A[d, j])
            elseif s > 0
                A[i, j] = 0.5 * A[s, j]
            elseif d > 0
                A[i, j] = 0.5 * A[d, j]
            else
                A[i, j] = 0.0
            end
            A[j, i] = A[i, j]  # Symmetric
        end
    end

    return A
end

"""
    compute_inbreeding(pedigree::Pedigree) -> Vector

Compute inbreeding coefficients for all individuals in the pedigree.

Inbreeding coefficient Fᵢ = Aₛₐ/2 where s and d are parents of i.
Alternatively, Fᵢ = Aᵢᵢ - 1.

# Returns
Vector of inbreeding coefficients
"""
function compute_inbreeding(pedigree::Pedigree)
    A = numerator_relationship_matrix(pedigree)
    return diag(A) .- 1.0
end

"""
    inverse_relationship_matrix(pedigree::Pedigree) -> Matrix

Compute A⁻¹ using Henderson's rules for efficiency.

See `henderson_rules_A_inverse` in henderson.jl for the sparse version.
This function returns a dense matrix.
"""
function inverse_relationship_matrix(pedigree::Pedigree)
    A_inv_sparse = henderson_rules_A_inverse(pedigree)
    return Matrix(A_inv_sparse)
end

# =============================================================================
# Genomic Relationship Matrix (G Matrix)
# =============================================================================

"""
    genomic_relationship_matrix(M::AbstractMatrix; method::Symbol=:vanraden1,
                                scale::Bool=true) -> Matrix

Compute the genomic relationship matrix (GRM) from marker data.

The GRM measures realized genetic relationships based on shared alleles
at genome-wide markers, capturing Mendelian sampling deviations.

# Methods

## :vanraden1 (VanRaden 2008, Method 1)
    G = ZZ' / (2∑pⱼ(1-pⱼ))

where Z is centered and scaled marker matrix.
This is most commonly used in practice.

## :vanraden2 (VanRaden 2008, Method 2)
    Gᵢⱼ = ∑(mᵢⱼ - 2pⱼ)(mᵢⱼ - 2pⱼ) / ∑2pⱼ(1-pⱼ)

Locus-by-locus computation.

## :yang (Yang et al. 2010)
    Gᵢⱼ = (1/m) ∑ (mᵢⱼ - 2pⱼ)(mᵢⱼ - 2pⱼ) / (2pⱼ(1-pⱼ))

Each locus contributes equally to the relationship.

# Arguments
- `M`: Genotype matrix (n individuals × m markers), coded as 0, 1, 2
- `method`: GRM computation method (default: :vanraden1)
- `scale`: If true, scale to have mean diagonal = 1 (default: true)

# Returns
n × n genomic relationship matrix

# Example
```julia
# Genotypes for 100 individuals at 10000 SNPs
M = rand(0:2, 100, 10000)
G = genomic_relationship_matrix(M)

# Check expected diagonal ≈ 1
mean(diag(G))  # ≈ 1.0
```

# Reference
VanRaden (2008); Yang et al. (2010); Sorensen & Gianola (2019), Chapter 11
"""
function genomic_relationship_matrix(M::AbstractMatrix{T};
                                     method::Symbol=:vanraden1,
                                     scale::Bool=true) where T<:Real
    n, m = size(M)

    if method == :vanraden1
        G = _grm_vanraden1(M)
    elseif method == :vanraden2
        G = _grm_vanraden2(M)
    elseif method == :yang
        G = _grm_yang(M)
    else
        throw(ArgumentError("Unknown method: $method. Use :vanraden1, :vanraden2, or :yang"))
    end

    # Scale to have mean diagonal = 1
    if scale
        mean_diag = mean(diag(G))
        if mean_diag > 0
            G ./= mean_diag
        end
    end

    # Ensure positive definiteness
    G = make_positive_definite(G)

    return G
end

"""
    _grm_vanraden1(M) -> Matrix

VanRaden Method 1: G = ZZ' / (2∑pq)
"""
function _grm_vanraden1(M::AbstractMatrix{T}) where T<:Real
    n, m = size(M)

    # Allele frequencies
    p = vec(mean(M, dims=1)) ./ 2
    q = 1 .- p

    # Centering matrix: Z = M - 2p'
    Z = M .- 2 .* p'

    # Scaling factor: 2∑pq
    scale = 2 * sum(p .* q)

    # GRM
    G = (Z * Z') ./ scale

    return G
end

"""
    _grm_vanraden2(M) -> Matrix

VanRaden Method 2: Locus-by-locus with consistent scaling
"""
function _grm_vanraden2(M::AbstractMatrix{T}) where T<:Real
    n, m = size(M)

    # Allele frequencies
    p = vec(mean(M, dims=1)) ./ 2

    G = zeros(T, n, n)

    for j in 1:m
        pj = p[j]
        if pj > 0 && pj < 1
            for i1 in 1:n
                z1 = M[i1, j] - 2*pj
                for i2 in i1:n
                    z2 = M[i2, j] - 2*pj
                    contrib = z1 * z2 / (2*pj*(1-pj))
                    G[i1, i2] += contrib
                    if i1 != i2
                        G[i2, i1] += contrib
                    end
                end
            end
        end
    end

    G ./= m

    return G
end

"""
    _grm_yang(M) -> Matrix

Yang et al. (2010) method: Each SNP weighted by its variance
"""
function _grm_yang(M::AbstractMatrix{T}) where T<:Real
    n, m = size(M)

    p = vec(mean(M, dims=1)) ./ 2

    G = zeros(T, n, n)
    n_snps_used = 0

    for j in 1:m
        pj = p[j]
        var_j = 2 * pj * (1 - pj)

        if var_j > 1e-10
            n_snps_used += 1
            for i1 in 1:n
                for i2 in i1:n
                    g_ij = (M[i1, j] - 2*pj) * (M[i2, j] - 2*pj) / var_j
                    G[i1, i2] += g_ij
                    if i1 != i2
                        G[i2, i1] += g_ij
                    end
                end
            end
        end
    end

    if n_snps_used > 0
        G ./= n_snps_used
    end

    return G
end

# =============================================================================
# Combined Relationship Matrix (H Matrix)
# =============================================================================

"""
    combined_relationship_matrix(A::AbstractMatrix, G::AbstractMatrix,
                                 genotyped::AbstractVector{Int};
                                 ω::Real=0.0) -> Matrix

Compute the combined pedigree-genomic relationship matrix H.

The H matrix (Legarra et al., 2009; Aguilar et al., 2010) combines
pedigree (A) and genomic (G) relationships:

    H = [A₁₁ + A₁₂A₂₂⁻¹(G-A₂₂)A₂₂⁻¹A₂₁   A₁₂A₂₂⁻¹G  ]
        [GA₂₂⁻¹A₂₁                        G          ]

where subscript 1 = non-genotyped, 2 = genotyped.

# Arguments
- `A`: Pedigree relationship matrix (full population)
- `G`: Genomic relationship matrix (genotyped individuals)
- `genotyped`: Indices of genotyped individuals
- `ω`: Blending parameter (default: 0, pure G)

# Returns
Combined H matrix

# Note
The inverse H⁻¹ has a simpler form and is usually computed directly.

# Reference
Legarra et al. (2009); Aguilar et al. (2010)
"""
function combined_relationship_matrix(A::AbstractMatrix{T}, G::AbstractMatrix{T},
                                       genotyped::AbstractVector{Int};
                                       ω::Real=0.0) where T<:Real
    n = size(A, 1)
    n_g = length(genotyped)
    non_genotyped = setdiff(1:n, genotyped)
    n_ng = length(non_genotyped)

    size(G) == (n_g, n_g) || throw(DimensionMismatch("G must be $n_g × $n_g"))

    # Partition A
    A11 = A[non_genotyped, non_genotyped]
    A12 = A[non_genotyped, genotyped]
    A21 = A[genotyped, non_genotyped]
    A22 = A[genotyped, genotyped]

    A22_inv = inv(Symmetric(A22))

    # Blend G with A22 if desired
    G_blended = (1 - ω) * G + ω * A22

    # Compute H blocks
    diff = G_blended - A22
    H11 = A11 + A12 * A22_inv * diff * A22_inv * A12'
    H12 = A12 * A22_inv * G_blended
    H21 = H12'
    H22 = G_blended

    # Assemble H
    H = zeros(T, n, n)
    H[non_genotyped, non_genotyped] = H11
    H[non_genotyped, genotyped] = H12
    H[genotyped, non_genotyped] = H21
    H[genotyped, genotyped] = H22

    return H
end

"""
    inverse_H_matrix(A_inv::AbstractMatrix, G_inv::AbstractMatrix,
                     A22::AbstractMatrix, genotyped::AbstractVector{Int}) -> Matrix

Compute H⁻¹ directly using Aguilar et al. (2010) formula.

    H⁻¹ = A⁻¹ + [0    0         ]
                [0  G⁻¹ - A₂₂⁻¹]

This is computationally efficient as it avoids computing H directly.

# Arguments
- `A_inv`: Inverse of pedigree relationship matrix
- `G_inv`: Inverse of genomic relationship matrix
- `A22`: Pedigree relationships among genotyped individuals
- `genotyped`: Indices of genotyped individuals

# Returns
Inverse of combined H matrix
"""
function inverse_H_matrix(A_inv::AbstractMatrix{T}, G_inv::AbstractMatrix{T},
                          A22::AbstractMatrix{T},
                          genotyped::AbstractVector{Int}) where T<:Real
    n = size(A_inv, 1)
    n_g = length(genotyped)

    size(G_inv) == (n_g, n_g) || throw(DimensionMismatch("G_inv must be $n_g × $n_g"))
    size(A22) == (n_g, n_g) || throw(DimensionMismatch("A22 must be $n_g × $n_g"))

    A22_inv = inv(Symmetric(A22))

    # H⁻¹ = A⁻¹ + adjustment for genotyped individuals
    H_inv = copy(A_inv)

    diff = G_inv - A22_inv
    H_inv[genotyped, genotyped] .+= diff

    return H_inv
end

# =============================================================================
# Relationship Matrix Utilities
# =============================================================================

"""
    relationship_coefficients(A::AbstractMatrix, id1::Int, id2::Int) -> NamedTuple

Extract relationship coefficients between two individuals.

# Returns
Named tuple with:
- `relationship`: Aᵢⱼ value
- `kinship`: φ = Aᵢⱼ/2 (probability of IBD allele)
- `inbreeding_1`: F₁ = A₁₁ - 1
- `inbreeding_2`: F₂ = A₂₂ - 1
"""
function relationship_coefficients(A::AbstractMatrix{T},
                                   id1::Int, id2::Int) where T<:Real
    n = size(A, 1)
    1 <= id1 <= n || throw(BoundsError("id1 out of range"))
    1 <= id2 <= n || throw(BoundsError("id2 out of range"))

    rel = A[id1, id2]
    kinship = rel / 2
    F1 = A[id1, id1] - 1
    F2 = A[id2, id2] - 1

    return (
        relationship = rel,
        kinship = kinship,
        inbreeding_1 = F1,
        inbreeding_2 = F2
    )
end

"""
    average_relationship(A::AbstractMatrix) -> Real

Compute average pairwise relationship in a population.

This measures genetic diversity; lower values indicate more diversity.
"""
function average_relationship(A::AbstractMatrix{T}) where T<:Real
    n = size(A, 1)
    if n < 2
        return 0.0
    end

    # Sum of off-diagonal elements
    total = sum(A) - sum(diag(A))
    n_pairs = n * (n - 1)

    return total / n_pairs
end

"""
    effective_population_size(A::AbstractMatrix) -> Real

Estimate effective population size from relationship matrix.

    Ne ≈ 1 / (2 × mean_kinship)

where mean_kinship is the average pairwise kinship coefficient.
"""
function effective_population_size(A::AbstractMatrix{T}) where T<:Real
    mean_kin = average_relationship(A) / 2
    if mean_kin > 0
        return 1 / (2 * mean_kin)
    else
        return Inf
    end
end
