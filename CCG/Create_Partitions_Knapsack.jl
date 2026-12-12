# Create_Partitions_Knapsack.jl
# Builds initial subset membership vectors for Knapsack SF column generation.
#
# For each solution block in the Feasible_Solutions file, each scenario is
# assigned to the candidate binary vector that gives it the highest feasible
# profit.  The result is a set of membership vectors (length S, 0/1) written
# one per line to the output file.
#
# If the feasible solutions file is "none" or missing, a single all-ones
# membership vector is written — the full-scenario set, for which x=0 is
# always a feasible certificate.
#
# Usage:
#   julia CCG/Create_Partitions_Knapsack.jl <type> <instance_file> \
#         <feasible_sol_file|none> <K> <output_file>
#
#   type             : KS | MK
#   instance_file    : e.g. Knapsack/instances/KS/KS_n10_S10_1.txt
#   feasible_sol_file: Samples/Knapsack/instances/Feasible_Solutions/KS/KS_n10_S10_1_K2_L100_T10.txt
#                      (or "none" → trivial full-set initialisation)
#   K                : number of desired subsets (used only for diagnostics)
#   output_file      : destination for subset membership file
#
# Output format: one subset per line, space-separated 0/1 values of length S.

const MK_DIMS_CP = 5

# =============================================================================
# INSTANCE READERS
# =============================================================================

function read_ks_instance_cp(path::String)
    n, S = 0, 0
    profits    = Vector{Vector{Float64}}()
    weights    = Vector{Vector{Float64}}()
    capacities = Vector{Float64}()
    open(path) do f
        hdr = readline(f)
        n = parse(Int, match(r"n=(\d+)", hdr).captures[1])
        S = parse(Int, match(r"S=(\d+)", hdr).captures[1])
        for _ in 1:S
            readline(f)
            push!(profits,    parse.(Float64, split(split(readline(f), ": ")[2])))
            push!(weights,    parse.(Float64, split(split(readline(f), ": ")[2])))
            push!(capacities, parse(Float64,       split(readline(f), ": ")[2]))
        end
    end
    return n, S, profits, weights, capacities
end

function read_mk_instance_cp(path::String)
    n, S = 0, 0
    profits    = Vector{Vector{Float64}}()
    weights    = Vector{Array{Float64,2}}()
    capacities = Vector{Vector{Float64}}()
    open(path) do f
        hdr = readline(f)
        n = parse(Int, match(r"n=(\d+)", hdr).captures[1])
        S = parse(Int, match(r"S=(\d+)", hdr).captures[1])
        for _ in 1:S
            readline(f)
            push!(profits, parse.(Float64, split(split(readline(f), ": ")[2])))
            w_mat = zeros(MK_DIMS_CP, n)
            for d in 1:MK_DIMS_CP
                w_mat[d, :] = parse.(Float64, split(split(readline(f), ": ")[2]))
            end
            push!(weights, w_mat)
            caps = zeros(MK_DIMS_CP)
            for d in 1:MK_DIMS_CP
                caps[d] = parse(Float64, split(readline(f), ": ")[2])
            end
            push!(capacities, caps)
        end
    end
    return n, S, profits, weights, capacities
end

# =============================================================================
# FEASIBLE SOLUTIONS FILE READER
# =============================================================================

function read_feasible_solutions_cp(path::String)
    # Returns Vector of solution blocks; each block is Vector{Vector{Int}} of
    # binary vectors (the K candidates selected in that pool solution).
    blocks  = Vector{Vector{Vector{Int}}}()
    current = Vector{Vector{Int}}()
    open(path) do f
        for line in eachline(f)
            line = strip(line)
            isempty(line) && continue
            if startswith(line, "Solution ")
                isempty(current) || push!(blocks, current)
                current = Vector{Vector{Int}}()
            else
                push!(current, parse.(Int, split(line)))
            end
        end
        isempty(current) || push!(blocks, current)
    end
    return blocks
end

# =============================================================================
# SCENARIO ASSIGNMENT
# =============================================================================

function ks_profit(s::Int, x::Vector{Int}, profits, weights, capacities)
    sum(weights[s][i] * x[i] for i in eachindex(x)) <= capacities[s] + 1e-6 ?
        sum(profits[s][i] * x[i] for i in eachindex(x)) : -Inf
end

function mk_profit(s::Int, x::Vector{Int}, profits, weights, capacities)
    n = length(x)
    all(sum(weights[s][d, i] * x[i] for i in 1:n) <= capacities[s][d] + 1e-6
        for d in 1:MK_DIMS_CP) ?
        sum(profits[s][i] * x[i] for i in 1:n) : -Inf
end

function build_subsets_from_block(
    S::Int,
    candidates::Vector{Vector{Int}},
    profit_fn::Function
)
    K_cand = length(candidates)
    K_cand == 0 && return Vector{Vector{Int}}()

    membership  = [zeros(Int, S) for _ in 1:K_cand]
    unassigned  = Int[]

    for s in 1:S
        best_k, best_p = 0, -Inf
        for k in 1:K_cand
            p = profit_fn(s, candidates[k])
            if p > best_p
                best_p = p
                best_k = k
            end
        end
        if best_k > 0 && isfinite(best_p)
            membership[best_k][s] = 1
        else
            push!(unassigned, s)
        end
    end

    result = filter(m -> any(m .> 0), membership)

    # Singleton fallback for any scenario with no feasible candidate in this block
    for s in unassigned
        v = zeros(Int, S); v[s] = 1
        push!(result, v)
    end

    return result
end

# =============================================================================
# MAIN
# =============================================================================

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) < 5
        println("Usage: julia CCG/Create_Partitions_Knapsack.jl <type> <instance_file> <feasible_sol_file|none> <K> <output_file>")
        println("  type             : KS | MK")
        println("  instance_file    : path to instance txt")
        println("  feasible_sol_file: path to Feasible_Solutions file, or 'none'")
        println("  K                : number of subsets (for diagnostics only)")
        println("  output_file      : where to write subset membership vectors")
        exit(1)
    end

    type_str    = uppercase(strip(ARGS[1]))
    inst_file   = ARGS[2]
    fs_file     = ARGS[3]
    K           = parse(Int, ARGS[4])
    output_file = ARGS[5]

    local n, S, profits, weights, capacities, profit_fn
    if type_str == "KS"
        n, S, profits, weights, capacities = read_ks_instance_cp(inst_file)
        profit_fn = (s, x) -> ks_profit(s, x, profits, weights, capacities)
    elseif type_str == "MK"
        n, S, profits, weights, capacities = read_mk_instance_cp(inst_file)
        profit_fn = (s, x) -> mk_profit(s, x, profits, weights, capacities)
    else
        error("Unknown type: $type_str. Use KS or MK.")
    end

    println("Instance : $(basename(inst_file))  n=$n  S=$S  K=$K")

    all_subsets = Vector{Vector{Int}}()

    use_trivial = fs_file == "none" || !isfile(fs_file)
    if use_trivial
        println("No feasible solutions — trivial full-set initialisation (x=0 certificate)")
        push!(all_subsets, ones(Int, S))
    else
        blocks = read_feasible_solutions_cp(fs_file)
        println("Loaded $(length(blocks)) solution blocks from $(basename(fs_file))")

        for (b, block) in enumerate(blocks)
            subsets = build_subsets_from_block(S, block, profit_fn)
            println("  Block $b : $(length(block)) candidates → $(length(subsets)) subsets")
            append!(all_subsets, subsets)
        end
    end

    unique_subsets = unique(all_subsets)
    println("Total unique subsets : $(length(unique_subsets))")

    out_dir = dirname(abspath(output_file))
    isempty(out_dir) || mkpath(out_dir)
    open(output_file, "w") do f
        for sub in unique_subsets
            println(f, join(sub, " "))
        end
    end
    println("Written to : $output_file")
end
