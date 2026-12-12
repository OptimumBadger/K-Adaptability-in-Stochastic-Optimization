# Evaluation_Phase.jl
# Phase 3: Evaluation Phase for Knapsack (KS) and Multidimensional Knapsack (MK)
# This file handles:
#   - Loading WS binary vectors and computing WS profit per scenario
#   - Loading K selected policies from Assignment Phase output
#   - Computing model profit: best of K policies per scenario (pure arithmetic, no LP)
#   - Computing gap = (WS_profit - model_profit) / WS_profit
#   - Saving results to JSON

using Printf
using Statistics
using Dates

include("Assignment_Phase.jl")   # reuse instance readers and binary vector loader

# =============================================================================
# WS PROFIT COMPUTATION
# =============================================================================

function compute_ws_profits_KS(n::Int, S::Int,
                                profits::Vector{Vector{Float64}},
                                weights::Vector{Vector{Float64}},
                                capacities::Vector{Float64},
                                ws_vectors::Vector{Vector{Int}})
    """WS profit for scenario s = profit of the scenario's own optimal solution."""
    ws_profits = zeros(S)
    for s in 1:S
        x = ws_vectors[s]
        if sum(weights[s][i] * x[i] for i in 1:n) <= capacities[s] + 1e-6
            ws_profits[s] = sum(profits[s][i] * x[i] for i in 1:n)
        end
    end
    return ws_profits
end

function compute_ws_profits_MK(n::Int, S::Int,
                                profits::Vector{Vector{Float64}},
                                weights::Vector{Array{Float64,2}},
                                capacities::Vector{Vector{Float64}},
                                ws_vectors::Vector{Vector{Int}})
    ws_profits = zeros(S)
    for s in 1:S
        x = ws_vectors[s]
        feasible = all(
            sum(weights[s][d, i] * x[i] for i in 1:n) <= capacities[s][d] + 1e-6
            for d in 1:MK_DIMS
        )
        if feasible
            ws_profits[s] = sum(profits[s][i] * x[i] for i in 1:n)
        end
    end
    return ws_profits
end

# =============================================================================
# MODEL PROFIT: BEST OF K POLICIES PER SCENARIO
# =============================================================================

function compute_model_profits_KS(n::Int, S::Int,
                                   profits::Vector{Vector{Float64}},
                                   weights::Vector{Vector{Float64}},
                                   capacities::Vector{Float64},
                                   selected_policies::Vector{Vector{Int}})
    """For each scenario, evaluate all K policies and take the highest feasible profit."""
    model_profits = zeros(S)
    for s in 1:S
        best = 0.0
        for x in selected_policies
            if sum(weights[s][i] * x[i] for i in 1:n) <= capacities[s] + 1e-6
                profit = sum(profits[s][i] * x[i] for i in 1:n)
                best = max(best, profit)
            end
        end
        model_profits[s] = best
    end
    return model_profits
end

function compute_model_profits_MK(n::Int, S::Int,
                                   profits::Vector{Vector{Float64}},
                                   weights::Vector{Array{Float64,2}},
                                   capacities::Vector{Vector{Float64}},
                                   selected_policies::Vector{Vector{Int}})
    model_profits = zeros(S)
    for s in 1:S
        best = 0.0
        for x in selected_policies
            feasible = all(
                sum(weights[s][d, i] * x[i] for i in 1:n) <= capacities[s][d] + 1e-6
                for d in 1:MK_DIMS
            )
            if feasible
                profit = sum(profits[s][i] * x[i] for i in 1:n)
                best = max(best, profit)
            end
        end
        model_profits[s] = best
    end
    return model_profits
end

# =============================================================================
# MAIN EVALUATION PHASE
# =============================================================================

function evaluation_phase(instance_file::String,
                           ws_binary_file::String,
                           selected_policies_file::String,
                           K::Int,
                           L::Int,
                           problem_type::Symbol)
    println("="^70)
    println("EVALUATION PHASE — $(problem_type)")
    println("Instance : $(basename(instance_file))")
    println("K = $K   L = $L")
    println("="^70)

    # ------------------------------------------------------------------ #
    # Step 1: Load instance data
    # ------------------------------------------------------------------ #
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

    # ------------------------------------------------------------------ #
    # Step 2: Load WS binary vectors and compute WS profits
    # ------------------------------------------------------------------ #
    println("\nStep 2: Computing wait-and-see profits...")
    ws_vectors = load_binary_vectors(ws_binary_file)
    if length(ws_vectors) != S
        error("WS binary file has $(length(ws_vectors)) vectors, expected S=$S")
    end

    ws_profits = if problem_type == :KS
        compute_ws_profits_KS(n, S, profits, weights, capacities, ws_vectors)
    else
        compute_ws_profits_MK(n, S, profits, weights, capacities, ws_vectors)
    end

    avg_ws = mean(ws_profits)
    println("  Average WS profit : $(round(avg_ws, digits=4))")

    # ------------------------------------------------------------------ #
    # Step 3: Load selected K policies
    # ------------------------------------------------------------------ #
    println("\nStep 3: Loading selected policies from $(basename(selected_policies_file))...")
    selected_policies = load_selected_policies(selected_policies_file)
    println("  Loaded $(length(selected_policies)) policies (expected K=$K)")
    if length(selected_policies) != K
        @warn "Loaded $(length(selected_policies)) policies but K=$K was specified"
    end

    # ------------------------------------------------------------------ #
    # Step 4: Compute model profit (best of K per scenario)
    # ------------------------------------------------------------------ #
    println("\nStep 4: Computing model profit (best of K=$(length(selected_policies)) policies per scenario)...")
    model_profits = if problem_type == :KS
        compute_model_profits_KS(n, S, profits, weights, capacities, selected_policies)
    else
        compute_model_profits_MK(n, S, profits, weights, capacities, selected_policies)
    end

    avg_model = mean(model_profits)
    println("  Average model profit : $(round(avg_model, digits=4))")

    # ------------------------------------------------------------------ #
    # Step 5: Gap
    # ------------------------------------------------------------------ #
    gap = avg_ws > 0 ? (avg_ws - avg_model) / avg_ws : 0.0
    gap_pct = gap * 100.0

    println("\n" * "="^70)
    println("RESULTS")
    println("="^70)
    @printf("  WS profit    : %.4f\n", avg_ws)
    @printf("  Model profit : %.4f\n", avg_model)
    @printf("  Gap          : %.2f%%\n", gap_pct)
    println("="^70)

    # ------------------------------------------------------------------ #
    # Step 6: Save JSON
    # ------------------------------------------------------------------ #
    project_root = dirname(dirname(dirname(@__FILE__)))
    inst_tag     = splitext(basename(instance_file))[1]
    type_str     = string(problem_type)
    _low_ev      = get(ENV, "KS_LOW", "") == "1"
    _mal_ev      = get(ENV, "KS_MALAGUTI", "") == "1"
    res_type_dir = _low_ev ? "$(type_str)_low" :
                   _mal_ev ? joinpath("Malaguti", type_str) : type_str
    results_dir  = joinpath(project_root, "Results", "Knapsack", res_type_dir)
    json_path    = joinpath(results_dir, "$(inst_tag)_K$(K)_L$(L).json")

    write_json_ev(json_path, Dict(
        "instance"      => basename(instance_file),
        "problem_type"  => type_str,
        "n"             => n,
        "S"             => S,
        "K"             => K,
        "L"             => L,
        "avg_ws_profit"    => avg_ws,
        "avg_model_profit" => avg_model,
        "gap_pct"          => gap_pct,
        "ws_profits"       => ws_profits,
        "model_profits"    => model_profits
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
# LOAD SELECTED POLICIES  (space-separated rows, no header)
# =============================================================================

function load_selected_policies(path::String)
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
# COMMAND-LINE INTERFACE
# =============================================================================

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) < 6
        println("Usage: julia Evaluation_Phase.jl <problem_type> <instance_file> <ws_binary_file> <selected_policies_file> <K> <L>")
        println("  problem_type           : KS or MK")
        println("  instance_file          : path to instance txt")
        println("  ws_binary_file         : path to WS binary vectors txt")
        println("  selected_policies_file : path to selected K policies txt")
        println("  K                      : number of selected policies")
        println("  L                      : pool slice size used during assignment")
        println("\nExample:")
        println("  julia Knapsack/Heuristic/Evaluation_Phase.jl KS \\")
        println("    Knapsack/instances/KS/KS_n10_S10_1.txt \\")
        println("    \"Samples/Knapsack/instances/Binary_vectors/KS/KS_n10_S10_1.txt\" \\")
        println("    \"Samples/Knapsack/Selected_Candidates/KS/KS_n10_S10_1_K2_L20.txt\" 2 20")
        exit(1)
    end

    problem_type           = Symbol(ARGS[1])
    instance_file          = ARGS[2]
    ws_binary_file         = ARGS[3]
    selected_policies_file = ARGS[4]
    K                      = parse(Int, ARGS[5])
    L                      = parse(Int, ARGS[6])

    results = evaluation_phase(instance_file, ws_binary_file, selected_policies_file, K, L, problem_type)

    println("\nDone.")
end
