# Create_Partitions_Knapsack_Recourse.jl
# Builds initial subset membership vectors for Knapsack SF Recourse column
# generation.
#
# Like Create_Partitions_Knapsack.jl but uses **soft-capacity profits**:
#   r_s(x) = profit_s(x) − α · max(0, weights_s^T x − cap_s)
# so capacity overruns are penalised at the per-instance α (resolved via
# get_alpha_for_file from Knapsack/RecoursePenalty.jl), not rejected. The
# best-candidate-per-scenario assignment is always finite.
#
# For each solution block in the Feasible_Solutions_Recourse file, each
# scenario is assigned to the candidate binary vector that maximises r_s(x).
# The result is a set of membership vectors (length S, 0/1) written one per
# line to the output file.
#
# If the feasible solutions file is "none" or missing, a single all-ones
# membership vector is written — the full-scenario set, for which x=0 is a
# trivially-feasible certificate (zero excess, zero profit).
#
# Usage:
#   julia CCG/Create_Partitions_Knapsack_Recourse.jl <type> <instance_file> \
#         <feasible_sol_file|none> <K> <output_file>
#
#   type             : KS | MK
#   instance_file    : e.g. Knapsack/new_instances/KS/KS_n10_S25_1.txt
#                       (α is auto-resolved from the basename)
#   feasible_sol_file: Samples/Knapsack/Feasible_Solutions_Recourse/KS/KS_n10_S100_1_K10_L300_T10.txt
#                       (or "none" → trivial full-set initialisation)
#   K                : number of desired subsets (used only for diagnostics)
#   output_file      : destination for subset membership file
#
# Output format: one subset per line, space-separated 0/1 values of length S.

const MK_DIMS_CP_R = 5

const _proj_root_cpr = dirname(@__DIR__)
include(joinpath(_proj_root_cpr, "Knapsack", "RecoursePenalty.jl"))

# =============================================================================
# INSTANCE READERS  (identical to Create_Partitions_Knapsack.jl)
# =============================================================================

function read_ks_instance_cpr(path::String)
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

function read_mk_instance_cpr(path::String)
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
            w_mat = zeros(MK_DIMS_CP_R, n)
            for d in 1:MK_DIMS_CP_R
                w_mat[d, :] = parse.(Float64, split(split(readline(f), ": ")[2]))
            end
            push!(weights, w_mat)
            caps = zeros(MK_DIMS_CP_R)
            for d in 1:MK_DIMS_CP_R
                caps[d] = parse(Float64, split(readline(f), ": ")[2])
            end
            push!(capacities, caps)
        end
    end
    return n, S, profits, weights, capacities
end

# =============================================================================
# FEASIBLE SOLUTIONS FILE READER  (identical block format)
# =============================================================================

function read_feasible_solutions_cpr(path::String)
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
# SCENARIO ASSIGNMENT  (soft capacity — always finite)
# =============================================================================

# r_s(x) = profit_s(x) − α · max(0, w_s^T x − cap_s)
function ks_profit_r(s::Int, x::Vector{Int}, profits, weights, capacities, α::Float64)
    load   = sum(weights[s][i] * x[i] for i in eachindex(x))
    excess = max(0.0, load - capacities[s])
    profit = sum(profits[s][i] * x[i] for i in eachindex(x))
    return profit - α * excess
end

# r_s(x) = profit_s(x) − α · Σ_d max(0, w_s^d^T x − cap_s^d)
function mk_profit_r(s::Int, x::Vector{Int}, profits, weights, capacities, α::Float64)
    n = length(x)
    excess = sum(max(0.0, sum(weights[s][d, i] * x[i] for i in 1:n) - capacities[s][d])
                 for d in 1:MK_DIMS_CP_R)
    profit = sum(profits[s][i] * x[i] for i in 1:n)
    return profit - α * excess
end

function build_subsets_from_block_r(
    S::Int,
    candidates::Vector{Vector{Int}},
    profit_fn::Function
)
    K_cand = length(candidates)
    K_cand == 0 && return Vector{Vector{Int}}()

    membership = [zeros(Int, S) for _ in 1:K_cand]

    for s in 1:S
        best_k, best_p = 0, -Inf
        for k in 1:K_cand
            p = profit_fn(s, candidates[k])
            if p > best_p
                best_p = p
                best_k = k
            end
        end
        # Soft-capacity profit is always finite, so best_k is always set.
        membership[best_k][s] = 1
    end

    return filter(m -> any(m .> 0), membership)
end

# =============================================================================
# MAIN
# =============================================================================

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) < 5
        println("Usage: julia CCG/Create_Partitions_Knapsack_Recourse.jl <type> <instance_file> <feasible_sol_file|none> <K> <output_file>")
        println("  type             : KS | MK")
        println("  instance_file    : path to instance txt (α auto-resolved from filename)")
        println("  feasible_sol_file: path to Feasible_Solutions_Recourse file, or 'none'")
        println("  K                : number of subsets (for diagnostics only)")
        println("  output_file      : where to write subset membership vectors")
        exit(1)
    end

    type_str    = uppercase(strip(ARGS[1]))
    inst_file   = ARGS[2]
    fs_file     = ARGS[3]
    K           = parse(Int, ARGS[4])
    output_file = ARGS[5]

    problem_type = type_str == "KS" ? :KS :
                   type_str == "MK" ? :MK :
                   error("Unknown type: $type_str. Use KS or MK.")

    α = get_alpha_for_file(problem_type, basename(inst_file))

    local n, S, profits, weights, capacities, profit_fn
    if problem_type == :KS
        n, S, profits, weights, capacities = read_ks_instance_cpr(inst_file)
        profit_fn = (s, x) -> ks_profit_r(s, x, profits, weights, capacities, α)
    else
        n, S, profits, weights, capacities = read_mk_instance_cpr(inst_file)
        profit_fn = (s, x) -> mk_profit_r(s, x, profits, weights, capacities, α)
    end

    println("Instance : $(basename(inst_file))  n=$n  S=$S  K=$K  α=$α")

    all_subsets = Vector{Vector{Int}}()

    use_trivial = fs_file == "none" || !isfile(fs_file)
    if use_trivial
        println("No feasible solutions — trivial full-set initialisation (x=0 certificate)")
        push!(all_subsets, ones(Int, S))
    else
        blocks = read_feasible_solutions_cpr(fs_file)
        println("Loaded $(length(blocks)) solution blocks from $(basename(fs_file))")

        for (b, block) in enumerate(blocks)
            subsets = build_subsets_from_block_r(S, block, profit_fn)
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
