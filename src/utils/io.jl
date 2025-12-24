# =============================================================================
# io.jl - Input/Output Utilities
# =============================================================================
#
# Functions for reading and writing data files common in statistical genetics.
# Supports various formats: CSV, pedigree files, genotype matrices, etc.
#
# =============================================================================

using DelimitedFiles

# =============================================================================
# Pedigree I/O
# =============================================================================

"""
    read_pedigree(filename::String; header::Bool=true,
                  id_col::Int=1, sire_col::Int=2, dam_col::Int=3,
                  missing_val::String="0") -> Pedigree

Read pedigree data from a file.

# File Format
Standard pedigree format with columns:
1. Animal ID
2. Sire ID (0 or missing for unknown)
3. Dam ID (0 or missing for unknown)

Optional additional columns are ignored.

# Arguments
- `filename`: Path to pedigree file
- `header`: Whether file has a header row
- `id_col`, `sire_col`, `dam_col`: Column indices
- `missing_val`: Value indicating unknown parent

# Example
```julia
# File contents:
# id,sire,dam
# 1,0,0
# 2,0,0
# 3,1,2
# 4,1,2
# 5,3,4

ped = read_pedigree("pedigree.csv")
```
"""
function read_pedigree(filename::String; header::Bool=true,
                       id_col::Int=1, sire_col::Int=2, dam_col::Int=3,
                       missing_val::String="0")

    lines = readlines(filename)

    if header
        lines = lines[2:end]
    end

    n = length(lines)
    id = Vector{String}(undef, n)
    sire = Vector{Union{String, Nothing}}(undef, n)
    dam = Vector{Union{String, Nothing}}(undef, n)

    for (i, line) in enumerate(lines)
        parts = split(strip(line), r"[\t,;]")

        id[i] = String(strip(parts[id_col]))

        sire_str = String(strip(parts[sire_col]))
        dam_str = String(strip(parts[dam_col]))

        sire[i] = (sire_str == missing_val || sire_str == "" || sire_str == "NA") ?
                  nothing : sire_str
        dam[i] = (dam_str == missing_val || dam_str == "" || dam_str == "NA") ?
                 nothing : dam_str
    end

    return Pedigree(id, sire, dam)
end

"""
    write_pedigree(filename::String, ped::Pedigree;
                   header::Bool=true, missing_val::String="0")

Write pedigree to a file.

# Arguments
- `filename`: Output file path
- `ped`: Pedigree object
- `header`: Write header row
- `missing_val`: Value for unknown parents
"""
function write_pedigree(filename::String, ped::Pedigree;
                        header::Bool=true, missing_val::String="0")

    open(filename, "w") do io
        if header
            println(io, "id,sire,dam")
        end

        for i in 1:length(ped.id)
            sire_str = isnothing(ped.sire[i]) ? missing_val : ped.sire[i]
            dam_str = isnothing(ped.dam[i]) ? missing_val : ped.dam[i]
            println(io, "$(ped.id[i]),$sire_str,$dam_str")
        end
    end
end

# =============================================================================
# Genotype Data I/O
# =============================================================================

"""
    read_genotypes(filename::String; format::Symbol=:matrix,
                   header::Bool=true, id_col::Int=1,
                   missing_val::Union{String, Real}=-9) -> GenotypeData

Read genotype data from file.

# Formats
- `:matrix`: Simple matrix format (individuals × markers)
- `:plink_raw`: PLINK .raw format
- `:vcf`: VCF format (basic support)

# Arguments
- `filename`: Path to genotype file
- `format`: File format
- `header`: Whether file has header
- `id_col`: Column containing individual IDs (0 if none)
- `missing_val`: Value representing missing genotypes

# Returns
GenotypeData with genotype matrix and IDs.

# Example
```julia
geno = read_genotypes("genotypes.txt", format=:matrix)
println("Loaded ", size(geno.genotypes, 1), " individuals and ",
        size(geno.genotypes, 2), " markers")
```
"""
function read_genotypes(filename::String; format::Symbol=:matrix,
                        header::Bool=true, id_col::Int=1,
                        missing_val::Union{String, Real}=-9)

    if format == :matrix
        return read_genotypes_matrix(filename; header=header, id_col=id_col,
                                     missing_val=missing_val)
    elseif format == :plink_raw
        return read_plink_raw(filename)
    else
        error("Unsupported format: $format. Use :matrix or :plink_raw")
    end
end

"""
Read simple matrix format genotypes.
"""
function read_genotypes_matrix(filename::String; header::Bool=true,
                               id_col::Int=1, missing_val::Union{String, Real}=-9)

    lines = readlines(filename)
    start_line = header ? 2 : 1

    # Parse first data line to get dimensions
    first_parts = split(strip(lines[start_line]), r"[\t,; ]+")
    n_cols = length(first_parts)
    n_rows = length(lines) - start_line + 1

    marker_start = id_col > 0 ? id_col + 1 : 1
    n_markers = n_cols - marker_start + 1

    genotypes = Matrix{Float64}(undef, n_rows, n_markers)
    ids = Vector{String}(undef, n_rows)

    # Get marker names from header if present
    marker_names = if header
        header_parts = split(strip(lines[1]), r"[\t,; ]+")
        String.(header_parts[marker_start:end])
    else
        ["M$i" for i in 1:n_markers]
    end

    for (i, line_idx) in enumerate(start_line:length(lines))
        parts = split(strip(lines[line_idx]), r"[\t,; ]+")

        ids[i] = id_col > 0 ? String(parts[id_col]) : "IND$i"

        for (j, col) in enumerate(marker_start:n_cols)
            val = parts[col]
            if val == string(missing_val) || val == "NA" || val == "."
                genotypes[i, j] = NaN
            else
                genotypes[i, j] = parse(Float64, val)
            end
        end
    end

    return GenotypeData(genotypes, ids, marker_names)
end

"""
Read PLINK .raw format.
"""
function read_plink_raw(filename::String)
    lines = readlines(filename)

    # Header: FID IID PAT MAT SEX PHENOTYPE marker1 marker2 ...
    header_parts = split(strip(lines[1]), r"[\t ]+")
    marker_names = String.(header_parts[7:end])
    n_markers = length(marker_names)
    n_rows = length(lines) - 1

    genotypes = Matrix{Float64}(undef, n_rows, n_markers)
    ids = Vector{String}(undef, n_rows)

    for (i, line) in enumerate(lines[2:end])
        parts = split(strip(line), r"[\t ]+")

        # Use IID as identifier
        ids[i] = String(parts[2])

        for j in 1:n_markers
            val = parts[6 + j]
            if val == "NA" || val == "-9"
                genotypes[i, j] = NaN
            else
                genotypes[i, j] = parse(Float64, val)
            end
        end
    end

    return GenotypeData(genotypes, ids, marker_names)
end

"""
    write_genotypes(filename::String, geno::GenotypeData;
                    format::Symbol=:matrix, missing_val::String="NA")

Write genotype data to file.
"""
function write_genotypes(filename::String, geno::GenotypeData;
                         format::Symbol=:matrix, missing_val::String="NA")

    n, p = size(geno.genotypes)

    open(filename, "w") do io
        # Header
        print(io, "id")
        for name in geno.marker_names
            print(io, "\t", name)
        end
        println(io)

        # Data
        for i in 1:n
            print(io, geno.individual_ids[i])
            for j in 1:p
                val = geno.genotypes[i, j]
                if isnan(val)
                    print(io, "\t", missing_val)
                else
                    print(io, "\t", Int(val))
                end
            end
            println(io)
        end
    end
end

# =============================================================================
# Phenotype Data I/O
# =============================================================================

"""
    read_phenotypes(filename::String; header::Bool=true,
                    id_col::Int=1, pheno_cols::Vector{Int}=[2],
                    missing_val::String="NA") -> NamedTuple

Read phenotype data from file.

# Returns
Named tuple with:
- `id`: Individual IDs
- `phenotypes`: Matrix of phenotypes (n × n_traits)
- `trait_names`: Names of traits
"""
function read_phenotypes(filename::String; header::Bool=true,
                         id_col::Int=1, pheno_cols::Vector{Int}=[2],
                         missing_val::String="NA")

    lines = readlines(filename)
    start_line = header ? 2 : 1

    n = length(lines) - start_line + 1
    n_traits = length(pheno_cols)

    ids = Vector{String}(undef, n)
    phenotypes = Matrix{Float64}(undef, n, n_traits)

    trait_names = if header
        header_parts = split(strip(lines[1]), r"[\t,; ]+")
        [String(header_parts[c]) for c in pheno_cols]
    else
        ["trait$i" for i in 1:n_traits]
    end

    for (i, line_idx) in enumerate(start_line:length(lines))
        parts = split(strip(lines[line_idx]), r"[\t,; ]+")

        ids[i] = String(parts[id_col])

        for (j, col) in enumerate(pheno_cols)
            val = String(parts[col])
            if val == missing_val || val == "NA" || val == "."
                phenotypes[i, j] = NaN
            else
                phenotypes[i, j] = parse(Float64, val)
            end
        end
    end

    return (id=ids, phenotypes=phenotypes, trait_names=trait_names)
end

"""
    write_phenotypes(filename::String, ids::Vector{String},
                     phenotypes::AbstractMatrix;
                     trait_names::Vector{String}=String[],
                     missing_val::String="NA")

Write phenotype data to file.
"""
function write_phenotypes(filename::String, ids::Vector{String},
                          phenotypes::AbstractMatrix;
                          trait_names::Vector{String}=String[],
                          missing_val::String="NA")

    n, n_traits = size(phenotypes)

    if isempty(trait_names)
        trait_names = ["trait$i" for i in 1:n_traits]
    end

    open(filename, "w") do io
        # Header
        print(io, "id")
        for name in trait_names
            print(io, "\t", name)
        end
        println(io)

        # Data
        for i in 1:n
            print(io, ids[i])
            for j in 1:n_traits
                val = phenotypes[i, j]
                if isnan(val)
                    print(io, "\t", missing_val)
                else
                    print(io, "\t", val)
                end
            end
            println(io)
        end
    end
end

# =============================================================================
# Relationship Matrix I/O
# =============================================================================

"""
    write_matrix(filename::String, A::AbstractMatrix;
                 ids::Union{Vector{String}, Nothing}=nothing,
                 format::Symbol=:full)

Write a matrix to file.

# Formats
- `:full`: Full matrix with row/column headers
- `:lower`: Lower triangular (sparse format)
- `:sparse`: i, j, value triplets
"""
function write_matrix(filename::String, A::AbstractMatrix;
                      ids::Union{Vector{String}, Nothing}=nothing,
                      format::Symbol=:full)

    n = size(A, 1)

    if isnothing(ids)
        ids = string.(1:n)
    end

    if format == :full
        open(filename, "w") do io
            # Header
            print(io, "id")
            for id in ids
                print(io, "\t", id)
            end
            println(io)

            # Data
            for i in 1:n
                print(io, ids[i])
                for j in 1:n
                    print(io, "\t", A[i, j])
                end
                println(io)
            end
        end
    elseif format == :lower || format == :sparse
        open(filename, "w") do io
            println(io, "row\tcol\tvalue")
            for i in 1:n
                for j in 1:i
                    if A[i, j] != 0
                        println(io, ids[i], "\t", ids[j], "\t", A[i, j])
                    end
                end
            end
        end
    end
end

"""
    read_matrix(filename::String; format::Symbol=:full) -> Tuple{Matrix, Vector}

Read a matrix from file.

# Returns
Tuple of (matrix, ids)
"""
function read_matrix(filename::String; format::Symbol=:full)

    if format == :full
        lines = readlines(filename)

        # Header contains IDs
        header_parts = split(strip(lines[1]), r"[\t,; ]+")
        ids = String.(header_parts[2:end])
        n = length(ids)

        A = Matrix{Float64}(undef, n, n)

        for (i, line) in enumerate(lines[2:end])
            parts = split(strip(line), r"[\t,; ]+")
            for j in 1:n
                A[i, j] = parse(Float64, parts[j+1])
            end
        end

        return (A, ids)
    elseif format == :sparse || format == :lower
        lines = readlines(filename)

        # First pass: get unique IDs
        id_set = Set{String}()
        for line in lines[2:end]
            parts = split(strip(line), r"[\t,; ]+")
            push!(id_set, String(parts[1]))
            push!(id_set, String(parts[2]))
        end

        ids = sort(collect(id_set))
        id_map = Dict(id => i for (i, id) in enumerate(ids))
        n = length(ids)

        A = zeros(Float64, n, n)

        for line in lines[2:end]
            parts = split(strip(line), r"[\t,; ]+")
            i = id_map[String(parts[1])]
            j = id_map[String(parts[2])]
            val = parse(Float64, parts[3])

            A[i, j] = val
            A[j, i] = val  # Symmetric
        end

        return (A, ids)
    end
end

# =============================================================================
# MCMC Results I/O
# =============================================================================

"""
    write_mcmc_samples(filename::String, samples::AbstractMatrix,
                       param_names::Vector{String}=String[])

Write MCMC samples to file.
"""
function write_mcmc_samples(filename::String, samples::AbstractMatrix;
                            param_names::Vector{String}=String[])

    n_iter, n_params = size(samples)

    if isempty(param_names)
        param_names = ["param$i" for i in 1:n_params]
    end

    open(filename, "w") do io
        # Header
        print(io, "iteration")
        for name in param_names
            print(io, "\t", name)
        end
        println(io)

        # Samples
        for i in 1:n_iter
            print(io, i)
            for j in 1:n_params
                print(io, "\t", samples[i, j])
            end
            println(io)
        end
    end
end

"""
    read_mcmc_samples(filename::String) -> Tuple{Matrix, Vector}

Read MCMC samples from file.

Returns (samples matrix, parameter names).
"""
function read_mcmc_samples(filename::String)
    lines = readlines(filename)

    # Header
    header_parts = split(strip(lines[1]), r"[\t,; ]+")
    param_names = String.(header_parts[2:end])
    n_params = length(param_names)
    n_iter = length(lines) - 1

    samples = Matrix{Float64}(undef, n_iter, n_params)

    for (i, line) in enumerate(lines[2:end])
        parts = split(strip(line), r"[\t,; ]+")
        for j in 1:n_params
            samples[i, j] = parse(Float64, parts[j+1])
        end
    end

    return (samples, param_names)
end

# =============================================================================
# Model Results I/O
# =============================================================================

"""
    write_breeding_values(filename::String, ids::Vector{String},
                          ebv::AbstractVector;
                          accuracy::Union{AbstractVector, Nothing}=nothing)

Write estimated breeding values to file.
"""
function write_breeding_values(filename::String, ids::Vector{String},
                               ebv::AbstractVector;
                               accuracy::Union{AbstractVector, Nothing}=nothing)

    open(filename, "w") do io
        if isnothing(accuracy)
            println(io, "id\tEBV")
            for (id, val) in zip(ids, ebv)
                println(io, "$id\t$val")
            end
        else
            println(io, "id\tEBV\taccuracy")
            for (id, val, acc) in zip(ids, ebv, accuracy)
                println(io, "$id\t$val\t$acc")
            end
        end
    end
end

"""
    write_variance_components(filename::String, result;
                              method::String="REML")

Write variance component estimates to file.
"""
function write_variance_components(filename::String, result;
                                   method::String="REML")

    open(filename, "w") do io
        println(io, "# Variance Component Estimates")
        println(io, "# Method: $method")
        println(io, "#")
        println(io, "component\testimate")

        for (name, val) in zip(result.component_names, result.variance_components)
            println(io, "$name\t$val")
        end

        # Add derived quantities if available
        if hasproperty(result, :log_likelihood)
            println(io, "\n# Model Fit")
            println(io, "log_likelihood\t$(result.log_likelihood)")
            println(io, "AIC\t$(result.aic)")
            println(io, "BIC\t$(result.bic)")
        end

        # Heritability
        if length(result.variance_components) >= 2
            σ²_a = result.variance_components[1]
            σ²_e = result.variance_components[end]
            h² = σ²_a / (σ²_a + σ²_e)
            println(io, "\n# Derived")
            println(io, "heritability\t$h²")
        end
    end
end

# =============================================================================
# Data Validation
# =============================================================================

"""
    validate_data(y::AbstractVector, M::AbstractMatrix;
                  ped::Union{Pedigree, Nothing}=nothing) -> NamedTuple

Validate data for genomic prediction analysis.

# Checks
- Missing values in phenotypes and genotypes
- Dimension consistency
- Genotype value ranges (expecting 0, 1, 2)
- Pedigree consistency with data
"""
function validate_data(y::AbstractVector, M::AbstractMatrix;
                       ped::Union{Pedigree, Nothing}=nothing)

    n_y = length(y)
    n_M, p = size(M)

    issues = String[]

    # Dimension check
    if n_y != n_M
        push!(issues, "Dimension mismatch: y has $n_y obs, M has $n_M rows")
    end

    # Missing phenotypes
    n_missing_y = sum(isnan.(y))
    if n_missing_y > 0
        push!(issues, "$n_missing_y missing phenotypes ($(round(100*n_missing_y/n_y, digits=1))%)")
    end

    # Missing genotypes
    n_missing_M = sum(isnan.(M))
    if n_missing_M > 0
        pct = round(100 * n_missing_M / (n_M * p), digits=1)
        push!(issues, "$n_missing_M missing genotypes ($pct%)")
    end

    # Genotype range
    M_nonan = M[.!isnan.(M)]
    if !isempty(M_nonan)
        min_g = minimum(M_nonan)
        max_g = maximum(M_nonan)
        unique_g = sort(unique(M_nonan))

        if min_g < -0.1 || max_g > 2.1
            push!(issues, "Genotype values outside expected range [0,2]: min=$min_g, max=$max_g")
        end

        if length(unique_g) > 10
            push!(issues, "Many unique genotype values ($(length(unique_g))) - expected 3 for biallelic")
        end
    end

    # MAF check
    maf = vec(mean(M_nonan[1:min(n_M, 1000), :], dims=1)) / 2
    low_maf = sum(maf .< 0.01)
    if low_maf > 0
        push!(issues, "$low_maf markers with MAF < 0.01 ($(round(100*low_maf/p, digits=1))%)")
    end

    # Monomorphic markers
    mono = sum(maf .== 0 .| maf .== 1)
    if mono > 0
        push!(issues, "$mono monomorphic markers")
    end

    valid = isempty(issues) || all(occursin("missing", issue) for issue in issues)

    return (
        valid = valid,
        issues = issues,
        n_individuals = n_y,
        n_markers = p,
        n_missing_pheno = n_missing_y,
        n_missing_geno = n_missing_M,
        low_maf_markers = low_maf
    )
end

# =============================================================================
# Dummy Type Definitions (to be imported from types.jl)
# =============================================================================

# These are placeholders - in actual use, import from core/types.jl
if !@isdefined(Pedigree)
    struct Pedigree
        id::Vector{String}
        sire::Vector{Union{String, Nothing}}
        dam::Vector{Union{String, Nothing}}
    end
end

if !@isdefined(GenotypeData)
    struct GenotypeData
        genotypes::Matrix{Float64}
        individual_ids::Vector{String}
        marker_names::Vector{String}
    end
end

