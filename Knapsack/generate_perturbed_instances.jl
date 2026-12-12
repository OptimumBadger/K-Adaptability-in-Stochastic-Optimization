using Random

# =============================================================================
# Perturbed knapsack instance generator.
#
# Reads multi-instance mean files from Knapsack/new_instances/mean_instances/
# and emits perturbed scenario files into Knapsack/new_instances/{KS, MK}/
# matching the format already used by Knapsack/instances/{KS, MK}/.
#
# Perturbation formula (per scenario s):
#   p_i^s = max( p_i · (1 + σ_{p,i}·ω^1_{i,s} + σ_{p,i}·ω^0_s), ε )
#   a_i^s = max( a_i · (1 + σ_{a,i}·ω^1_{i,s} + σ_{a,i}·ω^0_s), ε )
#   b^s   = max( b   · (1 + σ_b   ·ω^0_{b,s}),                ε )
#
# σ_{·,i} ~ U[0.2, 0.3]    (drawn once per item, shared across scenarios)
# σ_b     ~ U[0.2, 0.3]    (scalar for KS; per-dimension for MK)
# ω^1     ~ N(0,1)         (per (item, scenario))
# ω^0     ~ N(0,1)         (per scenario; for MK weights/capacity: per (dim, scenario))
#
# For MK, σ_a is drawn per (dimension, item) — each of the m constraint rows
# has its own σ_a vector of length n, and independent ω noise streams.
# =============================================================================

const SIGMA_LO = 0.1
const SIGMA_HI = 0.15
const POS_EPS  = 1e-3

# -----------------------------------------------------------------------------
# Types
# -----------------------------------------------------------------------------

struct KSMean
    n::Int
    profits::Vector{Float64}
    weights::Vector{Float64}
    capacity::Float64
end

struct MKMean
    n::Int
    dims::Int
    profits::Vector{Float64}
    weights::Matrix{Float64}     # dims × n
    capacities::Vector{Float64}  # length dims
end

# -----------------------------------------------------------------------------
# Mean-file parsers (multi-instance per file)
# -----------------------------------------------------------------------------

_parse_vec(line::AbstractString) = parse.(Float64, split(strip(split(line, ":"; limit=2)[2])))
_parse_scalar(line::AbstractString) = parse(Float64, strip(split(line, ":"; limit=2)[2]))

# Strip comments/blank lines, return clean content lines.
function _clean_lines(path::String)
    out = String[]
    for l in readlines(path)
        ls = strip(l)
        (isempty(ls) || startswith(ls, "#")) && continue
        push!(out, ls)
    end
    return out
end

function read_ks_means(path::String)
    lines = _clean_lines(path)
    instances = KSMean[]
    i = 1
    while i ≤ length(lines)
        hdr = match(r"^n=(\d+)\s+m=(\d+)$", lines[i])
        hdr === nothing && error("$path: expected `n=N m=M` header, got: $(lines[i])")
        n  = parse(Int, hdr.captures[1])
        mm = parse(Int, hdr.captures[2])
        mm == 1 || error("$path: KS mean expects m=1, got m=$mm")
        i += 1

        profits  = Float64[]
        weights  = Float64[]
        capacity = 0.0
        while i ≤ length(lines) && !startswith(lines[i], "n=")
            l = lines[i]
            if     startswith(l, "profits:")  ; profits  = _parse_vec(l)
            elseif startswith(l, "weights:")  ; weights  = _parse_vec(l)
            elseif startswith(l, "capacity:") ; capacity = _parse_scalar(l)
            end
            i += 1
        end

        length(profits) == n || error("$path: profits length $(length(profits)) ≠ n=$n")
        length(weights) == n || error("$path: weights length $(length(weights)) ≠ n=$n")
        push!(instances, KSMean(n, profits, weights, capacity))
    end
    return instances
end

function read_mk_means(path::String)
    lines = _clean_lines(path)
    instances = MKMean[]
    i = 1
    while i ≤ length(lines)
        hdr = match(r"^n=(\d+)\s+m=(\d+)$", lines[i])
        hdr === nothing && error("$path: expected `n=N m=M` header, got: $(lines[i])")
        n    = parse(Int, hdr.captures[1])
        dims = parse(Int, hdr.captures[2])
        i += 1

        profits    = Float64[]
        capacities = Float64[]
        weights    = zeros(Float64, dims, n)
        seen_dims  = Set{Int}()
        while i ≤ length(lines) && !startswith(lines[i], "n=")
            l = lines[i]
            if startswith(l, "profits:")
                profits = _parse_vec(l)
            elseif startswith(l, "capacities:")
                capacities = _parse_vec(l)
            elseif (m = match(r"^weights_(\d+):", l)) !== nothing
                d = parse(Int, m.captures[1])
                weights[d, :] = _parse_vec(l)
                push!(seen_dims, d)
            end
            i += 1
        end

        length(profits) == n         || error("$path: profits length $(length(profits)) ≠ n=$n")
        length(capacities) == dims   || error("$path: capacities length $(length(capacities)) ≠ m=$dims")
        seen_dims == Set(1:dims)     || error("$path: missing weights rows $(setdiff(Set(1:dims), seen_dims))")
        push!(instances, MKMean(n, dims, profits, weights, capacities))
    end
    return instances
end

# -----------------------------------------------------------------------------
# Perturbation
# -----------------------------------------------------------------------------

_unif_sigma(rng, dims...) = SIGMA_LO .+ (SIGMA_HI - SIGMA_LO) .* rand(rng, dims...)

function perturb_ks(mean::KSMean, S::Int, rng::AbstractRNG)
    n   = mean.n
    σ_c = _unif_sigma(rng, n)
    σ_a = _unif_sigma(rng, n)
    σ_b = first(_unif_sigma(rng, 1))

    profits    = Matrix{Float64}(undef, S, n)
    weights    = Matrix{Float64}(undef, S, n)
    capacities = Vector{Float64}(undef, S)

    for s in 1:S
        w0c, w0a, w0b = randn(rng), randn(rng), randn(rng)
        for i in 1:n
            w1c = randn(rng); w1a = randn(rng)
            profits[s, i] = max(mean.profits[i] * (1 + σ_c[i]*w1c + σ_c[i]*w0c), POS_EPS)
            weights[s, i] = max(mean.weights[i] * (1 + σ_a[i]*w1a + σ_a[i]*w0a), POS_EPS)
        end
        capacities[s] = max(mean.capacity * (1 + σ_b*w0b), POS_EPS)
    end
    return profits, weights, capacities
end

function perturb_mk(mean::MKMean, S::Int, rng::AbstractRNG)
    n, D = mean.n, mean.dims
    σ_c  = _unif_sigma(rng, n)       # per item, profits
    σ_a  = _unif_sigma(rng, D, n)    # per (dim, item), weights
    σ_b  = _unif_sigma(rng, D)       # per dim, capacity

    profits    = Matrix{Float64}(undef, S, n)
    weights    = Array{Float64}(undef, S, D, n)
    capacities = Matrix{Float64}(undef, S, D)

    for s in 1:S
        w0c = randn(rng)
        for i in 1:n
            w1c = randn(rng)
            profits[s, i] = max(mean.profits[i] * (1 + σ_c[i]*w1c + σ_c[i]*w0c), POS_EPS)
        end
        for d in 1:D
            w0a = randn(rng); w0b = randn(rng)
            for i in 1:n
                w1a = randn(rng)
                weights[s, d, i] = max(mean.weights[d, i] * (1 + σ_a[d, i]*w1a + σ_a[d, i]*w0a), POS_EPS)
            end
            capacities[s, d] = max(mean.capacities[d] * (1 + σ_b[d]*w0b), POS_EPS)
        end
    end
    return profits, weights, capacities
end

# -----------------------------------------------------------------------------
# Writers — match Knapsack/instances/{KS, MK}/ format
# -----------------------------------------------------------------------------

function write_ks_instance(path::String, n::Int, S::Int, profits, weights, capacities)
    open(path, "w") do f
        println(f, "n=$n S=$S")
        for s in 1:S
            println(f, "# scenario $s")
            println(f, "profits: ", join(round.(profits[s, :], digits=3), " "))
            println(f, "weights: ", join(round.(weights[s, :], digits=3), " "))
            println(f, "capacity: $(round(capacities[s], digits=3))")
        end
    end
end

function write_mk_instance(path::String, n::Int, S::Int, dims::Int, profits, weights, capacities)
    open(path, "w") do f
        println(f, "n=$n S=$S dims=$dims")
        for s in 1:S
            println(f, "# scenario $s")
            println(f, "profits: ", join(round.(profits[s, :], digits=3), " "))
            for d in 1:dims
                println(f, "weights_$d: ", join(round.(weights[s, d, :], digits=3), " "))
            end
            for d in 1:dims
                println(f, "capacity_$d: $(round(capacities[s, d], digits=3))")
            end
        end
    end
end

# -----------------------------------------------------------------------------
# Drivers
# -----------------------------------------------------------------------------

function generate_ks_set(mean_dir::String, out_dir::String, ns, Ss)
    mkpath(out_dir)
    written = 0; missing_means = String[]
    for n in ns
        mean_file = joinpath(mean_dir, "KS_n$(n).txt")
        if !isfile(mean_file)
            push!(missing_means, mean_file); continue
        end
        bases = read_ks_means(mean_file)
        for (k, base) in enumerate(bases), S in Ss
            rng = MersenneTwister(hash((:KS, n, S, k)))
            profits, weights, capacities = perturb_ks(base, S, rng)
            out = joinpath(out_dir, "KS_n$(n)_S$(S)_$(k).txt")
            write_ks_instance(out, n, S, profits, weights, capacities)
            written += 1
        end
    end
    return written, missing_means
end

function generate_mk_set(mean_dir::String, out_dir::String, ns, Ss)
    mkpath(out_dir)
    written = 0; missing_means = String[]
    for n in ns
        mean_file = joinpath(mean_dir, "MK_n$(n).txt")
        if !isfile(mean_file)
            push!(missing_means, mean_file); continue
        end
        bases = read_mk_means(mean_file)
        for (k, base) in enumerate(bases), S in Ss
            rng = MersenneTwister(hash((:MK, n, S, k)))
            profits, weights, capacities = perturb_mk(base, S, rng)
            out = joinpath(out_dir, "MK_n$(n)_S$(S)_$(k).txt")
            write_mk_instance(out, n, S, base.dims, profits, weights, capacities)
            written += 1
        end
    end
    return written, missing_means
end

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

if abspath(PROGRAM_FILE) == @__FILE__
let
    new_root = joinpath(@__DIR__, "new_instances")
    mean_dir = joinpath(new_root, "mean_instances")

    ns = [10, 20, 30, 40, 50]
    Ss = [25, 50, 100]

    println("="^70)
    println("Perturbed knapsack instance generation")
    println("Mean dir : $mean_dir")
    println("Output   : $new_root/{KS_low, MK_low}")
    println("Grid     : n ∈ $ns, S ∈ $Ss")
    println("="^70)

    w_ks, miss_ks = generate_ks_set(mean_dir, joinpath(new_root, "KS_low"), ns, Ss)
    println("KS : wrote $w_ks instances")

    w_mk, miss_mk = generate_mk_set(mean_dir, joinpath(new_root, "MK_low"), ns, Ss)
    println("MK : wrote $w_mk instances")

    total = w_ks + w_mk
    println("="^70)
    println("Total instances written: $total")
    missing_all = vcat(miss_ks, miss_mk)
    if !isempty(missing_all)
        println("\nMissing mean files:")
        for p in missing_all; println("  $p"); end
    end
end
end
