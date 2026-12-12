# Evaluation_Phase_Recourse.jl
# Phase 3 with recourse: evaluates K selected policies allowing capacity violations,
# penalized at α per unit excess (α per-instance, see Knapsack/RecoursePenalty.jl).
# WS profits are still computed feasibly.

include("Assignment_Phase_Recourse.jl")   # brings in get_alpha_for_file, readers, helpers

using Statistics

# =============================================================================
# WS PROFIT — read pre-computed costs stored in the recourse WS binary file
# =============================================================================

function load_ws_costs_recourse(path::String)
    costs = Float64[]
    open(path) do f
        readline(f)   # header line
        for line in eachline(f)
            line = strip(line)
            if startswith(line, "# ws_cost:")
                push!(costs, parse(Float64, split(line, ": ")[2]))
            end
        end
    end
    return costs
end

# =============================================================================
# RECOURSE MODEL PROFIT: BEST OF K POLICIES (PENALIZED) PER SCENARIO
# =============================================================================

function compute_model_profits_KS_recourse(n::Int, S::Int,
                                            profits::Vector{Vector{Float64}},
                                            weights::Vector{Vector{Float64}},
                                            capacities::Vector{Float64},
                                            selected_policies::Vector{Vector{Int}},
                                            α::Float64)
    model_profits = zeros(S)
    profit_parts  = zeros(S)
    penalty_parts = zeros(S)
    for s in 1:S
        best = -Inf
        best_gross = 0.0
        best_pen   = 0.0
        for x in selected_policies
            gross  = sum(profits[s][i] * x[i] for i in 1:n)
            excess = max(0.0, sum(weights[s][i] * x[i] for i in 1:n) - capacities[s])
            pen    = α * excess
            net    = gross - pen
            if net > best
                best = net; best_gross = gross; best_pen = pen
            end
        end
        model_profits[s] = best
        profit_parts[s]  = best_gross
        penalty_parts[s] = best_pen
    end
    return model_profits, profit_parts, penalty_parts
end

function compute_model_profits_MK_recourse(n::Int, S::Int,
                                            profits::Vector{Vector{Float64}},
                                            weights::Vector{Array{Float64,2}},
                                            capacities::Vector{Vector{Float64}},
                                            selected_policies::Vector{Vector{Int}},
                                            α::Float64)
    model_profits = zeros(S)
    profit_parts  = zeros(S)
    penalty_parts = zeros(S)
    for s in 1:S
        best = -Inf
        best_gross = 0.0
        best_pen   = 0.0
        for x in selected_policies
            gross = sum(profits[s][i] * x[i] for i in 1:n)
            excess_sum = sum(
                max(0.0, sum(weights[s][d, i] * x[i] for i in 1:n) - capacities[s][d])
                for d in 1:MK_DIMS
            )
            pen = α * excess_sum
            net = gross - pen
            if net > best
                best = net; best_gross = gross; best_pen = pen
            end
        end
        model_profits[s] = best
        profit_parts[s]  = best_gross
        penalty_parts[s] = best_pen
    end
    return model_profits, profit_parts, penalty_parts
end

# =============================================================================
# LOAD SELECTED POLICIES
# =============================================================================

function load_selected_policies_r(path::String)
    policies = Vector{Vector{Int}}()
    open(path) do f
        for line in eachline(f)
            line = strip(line)
            isempty(line) && continue
            push!(policies, parse.(Int, split(line)))
        end
    end
    return policies
end

# =============================================================================
# MAIN EVALUATION PHASE (RECOURSE)
# =============================================================================

function evaluation_phase_recourse(instance_file::String,
                                    ws_binary_file::String,
                                    selected_policies_file::String,
                                    K::Int, L::Int,
                                    problem_type::Symbol)
    α = get_alpha_for_file(problem_type, basename(instance_file))
    println("="^70)
    println("EVALUATION PHASE (RECOURSE, α=$(round(α, digits=4))) — $(problem_type)")
    println("Instance : $(basename(instance_file))")
    println("K = $K   L = $L")
    println("="^70)

    println("\nStep 1: Loading instance data...")
    local n, S, profits, weights, capacities
    if problem_type == :KS
        n, S, profits, weights, capacities = read_ks_instance(instance_file)
    elseif problem_type == :MK
        n, S, profits, weights, capacities = read_mk_instance(instance_file)
    else
        error("Unknown problem_type: $problem_type. Use :KS or :MK.")
    end
    println("  n=$n  S=$S")

    println("\nStep 2: Loading pre-computed wait-and-see profits...")
    ws_profits = load_ws_costs_recourse(ws_binary_file)
    length(ws_profits) != S && error("WS file has $(length(ws_profits)) costs, expected S=$S")
    avg_ws = mean(ws_profits)
    @printf("  Average WS profit : %.4f\n", avg_ws)

    println("\nStep 3: Loading selected policies from $(basename(selected_policies_file))...")
    selected_policies = load_selected_policies_r(selected_policies_file)
    println("  Loaded $(length(selected_policies)) policies (expected K=$K)")
    length(selected_policies) != K && @warn "Loaded $(length(selected_policies)) policies but K=$K was specified"

    println("\nStep 4: Computing recourse model profit (best of K=$(length(selected_policies)) policies per scenario)...")
    model_profits, profit_parts, penalty_parts = if problem_type == :KS
        compute_model_profits_KS_recourse(n, S, profits, weights, capacities, selected_policies, α)
    else
        compute_model_profits_MK_recourse(n, S, profits, weights, capacities, selected_policies, α)
    end
    avg_model        = mean(model_profits)
    avg_profit_part  = mean(profit_parts)
    avg_penalty_part = mean(penalty_parts)
    @printf("  Average model profit   : %.4f\n",      avg_model)
    @printf("    profit part (cᵀx)    : %.4f\n",      avg_profit_part)
    @printf("    penalty part (α·v)   : %.4f\n",      avg_penalty_part)

    gap     = avg_ws > 0 ? (avg_ws - avg_model) / avg_ws : 0.0
    gap_pct = gap * 100.0

    println("\n" * "="^70)
    println("RESULTS")
    println("="^70)
    @printf("  WS profit    : %.4f\n", avg_ws)
    @printf("  Model profit : %.4f\n", avg_model)
    @printf("  Gap          : %.2f%%\n", gap_pct)
    println("="^70)

    project_root = dirname(dirname(dirname(@__FILE__)))
    inst_tag     = splitext(basename(instance_file))[1]
    type_str     = string(problem_type)
    _low_ev      = get(ENV, "KS_LOW", "") == "1"
    res_root     = _low_ev ? "Recourse_low" : "Recourse"
    results_dir  = joinpath(project_root, "Results", "Knapsack", res_root, type_str)
    json_path    = joinpath(results_dir, "$(inst_tag)_K$(K)_L$(L).json")

    write_json_ev(json_path, Dict(
        "instance"               => basename(instance_file),
        "problem_type"           => type_str,
        "n"                      => n,
        "S"                      => S,
        "K"                      => K,
        "L"                      => L,
        "avg_ws_profit"          => avg_ws,
        "avg_model_profit"       => avg_model,
        "avg_model_profit_part"  => avg_profit_part,
        "avg_model_penalty_part" => avg_penalty_part,
        "gap_pct"                => gap_pct,
        "ws_profits"             => ws_profits,
        "model_profits"          => model_profits,
        "model_profit_parts"     => profit_parts,
        "model_penalty_parts"    => penalty_parts
    ))
    println("Results saved to: $json_path")

    return Dict(
        "ws_profits"       => ws_profits,
        "model_profits"    => model_profits,
        "avg_ws_profit"    => avg_ws,
        "avg_model_profit" => avg_model,
        "gap"              => gap,
        "gap_pct"          => gap_pct
    )
end

# =============================================================================
# COMMAND-LINE INTERFACE
# =============================================================================

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) < 6
        println("Usage: julia Evaluation_Phase_Recourse.jl <problem_type> <instance_file> <ws_binary_file> <selected_policies_file> <K> <L>")
        println("  problem_type           : KS or MK")
        println("  instance_file          : path to instance txt")
        println("  ws_binary_file         : path to WS binary vectors txt")
        println("  selected_policies_file : path to recourse-trained selected K policies txt")
        println("  K                      : number of selected policies")
        println("  L                      : pool slice size used during assignment")
        println("\nExample:")
        println("  julia Knapsack/Heuristic/Evaluation_Phase_Recourse.jl KS \\")
        println("    Knapsack/instances/KS/KS_n10_S10_1.txt \\")
        println("    \"Samples/Knapsack/instances/Binary_vectors/KS/KS_n10_S10_1.txt\" \\")
        println("    \"Samples/Knapsack/Selected_Candidates_Recourse/KS/KS_n10_S10_1_K2_L20.txt\" 2 20")
        exit(1)
    end

    problem_type           = Symbol(ARGS[1])
    instance_file          = ARGS[2]
    ws_binary_file         = ARGS[3]
    selected_policies_file = ARGS[4]
    K                      = parse(Int, ARGS[5])
    L                      = parse(Int, ARGS[6])

    results = evaluation_phase_recourse(instance_file, ws_binary_file,
                                        selected_policies_file, K, L, problem_type)
    println("\nDone.")
end
