# CG_AF_KnapsackRecourse.jl
# Entry point for Knapsack (KS/MK) Column Generation — Assignment Formulation (Recourse)
# Capacity constraints are soft — violations penalised at PENALTY_R per unit excess.
#
# Usage:
#   julia CCG/CG_AF_KnapsackRecourse.jl <problem_type> <instance_file> <K> <L> <pool_file> [work_budget]
#
#   problem_type : KS | MK
#   instance_file: path to instance txt (e.g. Knapsack/instances/KS/KS_n10_S10_1.txt)
#   K            : number of policies to select
#   L            : number of initial vectors to use (first L from pool_file)
#   pool_file    : path to recourse binary vectors file
#   work_budget  : total Gurobi work unit cap (default 30000.0)

using Printf
using Dates
using Statistics

include("KnapsackRecourseAF.jl")
include("BranchAndBoundCore.jl")
include("BranchAndBoundKnapsackRecourse.jl")

# =============================================================================
# JSON HELPERS
# =============================================================================

function _json_escape_kafr(v::String)
    return "\"" * replace(v, "\\" => "\\\\", "\"" => "\\\"", "\n" => "\\n", "\t" => "\\t") * "\""
end

function _json_val_kafr(x)
    if x === nothing;         return "null"
    elseif x isa Bool;        return x ? "true" : "false"
    elseif x isa Integer;     return string(x)
    elseif x isa AbstractFloat
        (isnan(x) || !isfinite(x)) && return "null"
        return string(x)
    elseif x isa String;      return _json_escape_kafr(x)
    elseif x isa AbstractVector
        return "[" * join([_json_val_kafr(v) for v in x], ", ") * "]"
    elseif x isa Dict
        items = [_json_escape_kafr(string(k)) * ": " * _json_val_kafr(v) for (k, v) in x]
        return "{" * join(items, ", ") * "}"
    else
        return _json_escape_kafr(string(x))
    end
end

function _write_json_kafr(path::String, data)
    open(path, "w") do io
        write(io, _json_val_kafr(data))
        write(io, "\n")
    end
end

# =============================================================================
# CLI
# =============================================================================

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) < 5
        println("Usage: julia CCG/CG_AF_KnapsackRecourse.jl <problem_type> <instance_file> <K> <L> <pool_file> [work_budget] [mode]")
        println("  problem_type : KS | MK")
        println("  instance_file: path to instance txt")
        println("  K            : number of policies to select")
        println("  L            : number of initial vectors (first L from pool_file)")
        println("  pool_file    : path to recourse binary vectors file")
        println("  work_budget  : total work unit cap (default 600.0)")
        println("  mode         : BB (most-fractional B&B) | BB_P (product-branching B&B)")
        println("                 BB_FA (most-fractional B&B, x_bar averaged only over scenarios with g_s < lambda_s*)")
        println("                 omit for MIP pricing")
        println("\nExamples:")
        println("  julia CCG/CG_AF_KnapsackRecourse.jl KS Knapsack/instances/KS/KS_n10_S10_1.txt 2 100 Samples/Knapsack/instances/Binary_vectors/Heuristic_solution_pool_recourse/KS_n10_S100.txt")
        println("  julia CCG/CG_AF_KnapsackRecourse.jl KS Knapsack/instances/KS/KS_n10_S10_1.txt 2 100 Samples/Knapsack/instances/Binary_vectors/Heuristic_solution_pool_recourse/KS_n10_S100.txt 600 BB")
        println("  julia CCG/CG_AF_KnapsackRecourse.jl MK Knapsack/instances/MK/MK_n10_S25_1.txt 3 100 Samples/Knapsack/instances/Binary_vectors/Heuristic_solution_pool_recourse/MK_n10_S100.txt 600")
        exit(1)
    end

    problem_type_str  = uppercase(strip(ARGS[1]))
    problem_type      = problem_type_str == "KS" ? :KS : :MK
    instance_file     = ARGS[2]
    K                 = parse(Int, ARGS[3])
    L                 = parse(Int, ARGS[4])
    pool_file         = ARGS[5]
    total_work_budget = length(ARGS) >= 6 ? parse(Float64, ARGS[6]) : 600.0

    arg7                  = length(ARGS) >= 7 ? uppercase(strip(ARGS[7])) : ""
    use_bb_pricing        = arg7 in ("BB", "BB_F", "BB_P", "BB_FA")
    bb_branching_strategy = arg7 == "BB_P"  ? "P"  :
                            arg7 == "BB_FA" ? "FA" : "F"
    mode_tag              = !use_bb_pricing              ? "std"   :
                            bb_branching_strategy == "P"  ? "BB_P"  :
                            bb_branching_strategy == "FA" ? "BB_FA" : "BB"

    # Optional 8th arg: α multiplier k (default PENALTY_K=2.0). When set, α is
    # computed as k * ratio(instance) instead of using the pre-baked lookup.
    k_multiplier          = length(ARGS) >= 8 ? parse(Float64, ARGS[8]) : PENALTY_K
    instance_alpha        = k_multiplier == PENALTY_K ?
                              get_alpha_for_file(problem_type, basename(instance_file)) :
                              k_multiplier * get_ratio_for_file(problem_type, basename(instance_file))

    # ARGS[9]: budget mode. Either "work" (default; ARGS[6] is total_work_budget in GWU)
    #          or "time" (ARGS[6] is reinterpreted as total_time_budget_s in seconds).
    budget_mode_str     = length(ARGS) >= 9 ? lowercase(strip(ARGS[9])) : "work"
    if !(budget_mode_str in ("work", "time"))
        error("ARGS[9] must be \"work\" or \"time\", got \"$budget_mode_str\"")
    end
    budget_type         = budget_mode_str == "time" ? :time_seconds : :work_units
    total_time_budget_s = budget_type == :time_seconds ? total_work_budget : Inf
    opt_time_limit_s    = 1800.0  # Phase-1 cap = 30 min in time mode
    if budget_type == :time_seconds
        total_work_budget = Inf   # WU path never fires in time mode
    end

    println("="^70)
    println("COLUMN GENERATION RECOURSE — KNAPSACK  ($problem_type_str)")
    println("="^70)
    println("Instance     : $(basename(instance_file))")
    println("K            : $K")
    println("L            : $L")
    println("Pool file    : $(basename(pool_file))")
    if budget_type == :time_seconds
        println("Time budget  : $(total_time_budget_s) s   (opt Phase-1 cap: $(opt_time_limit_s) s)")
    else
        println("Work budget  : $total_work_budget")
    end
    println("Penalty (α)  : $instance_alpha   (k = $k_multiplier)")
    bb_branching_desc = bb_branching_strategy == "P"  ? "product/sensitivity" :
                        bb_branching_strategy == "FA" ? "most-fractional, lambda*-active set" :
                                                        "most-fractional"
    println("Pricing mode : $(use_bb_pricing ? "branch-and-bound (branching: $bb_branching_desc)" : "MIP")")
    println("="^70)
    println()

    start_time = time()

    # ── Load instance ─────────────────────────────────────────────────────────
    local n, S, profits, weights, capacities
    if problem_type == :KS
        n, S, profits, weights, capacities = read_ks_instance(instance_file)
    else
        n, S, profits, weights, capacities = read_mk_instance(instance_file)
    end
    println("n=$n  S=$S")

    inst_tag     = splitext(basename(instance_file))[1]
    project_root = dirname(@__DIR__)

    # ── Load solution pool (initial columns) ──────────────────────────────────
    if !isfile(pool_file)
        error("Pool file not found: $pool_file")
    end
    all_pool_vectors    = load_binary_vectors(pool_file)
    if L > length(all_pool_vectors)
        error("L=$L exceeds available vectors ($(length(all_pool_vectors))) in $pool_file")
    end
    initial_binary_vectors = all_pool_vectors[1:L]
    println("Loaded $(length(initial_binary_vectors)) initial vectors (first L=$L of $(basename(pool_file)))")

    # ── Encode scenarios ──────────────────────────────────────────────────────
    scenarios = if problem_type == :KS
        encode_scenarios_KS_r(profits, weights, capacities, n, S)
    else
        encode_scenarios_MK_r(profits, weights, capacities, n, S)
    end

    # ── f_s: recourse cost of WS solution for each scenario ───────────────────
    # Used as reference costs in the master; set to zeros since WS not computed.
    f_s = zeros(S)

    # ── Problem data ──────────────────────────────────────────────────────────
    problem_data = Dict{String, Any}(
        "n"                    => n,
        "problem_type"         => problem_type,
        "dims"                 => MK_DIMS,
        "S"                    => S,
        "K"                    => K,
        "instance"             => instance_file,
        "f_s"                  => f_s,
        "penalty"              => instance_alpha,
        "use_decomp"           => false,
        "convergence_tol"      => 0.01,
        "use_bb_pricing"       => use_bb_pricing,
        "bb_branching_strategy" => bb_branching_strategy,
        # Names the per-node BB trace files when BB_LOG=1 (see BranchAndBoundCore).
        "bb_log_tag"           => "$(inst_tag)_K$(K)_L$(L)_$(mode_tag)"
    )

    # ── Log files ─────────────────────────────────────────────────────────────
    logs_dir = joinpath(@__DIR__, "logs")
    isdir(logs_dir) || mkpath(logs_dir)
    ts       = Dates.format(now(), "YYYYmmdd_HHMMSS")
    master_log_file  = joinpath(logs_dir, "CG_Recourse_$(problem_type_str)_$(inst_tag)_K$(K)_L$(L)_$(mode_tag)_master_$(ts).log")
    pricing_log_file = joinpath(logs_dir, "CG_Recourse_$(problem_type_str)_$(inst_tag)_K$(K)_L$(L)_$(mode_tag)_pricing_$(ts).log")

    for lf in [master_log_file, pricing_log_file]
        open(lf, "w") do file
            println(file, "="^70)
            println(file, "CG RECOURSE KNAPSACK — $problem_type_str   $(basename(instance_file))   K=$K")
            println(file, "Started: $(now())")
            println(file, "="^70)
        end
    end
    println("Logs:")
    println("  Master  : $master_log_file")
    println("  Pricing : $pricing_log_file")
    println()

    # ── Run CG ────────────────────────────────────────────────────────────────
    eval_cost_fn  = problem_type == :KS ? evaluate_cost_KS_r  : evaluate_cost_MK_r
    eval_batch_fn = problem_type == :KS ? evaluate_cost_batch_KS_r : evaluate_cost_batch_MK_r

    results = column_generation_algorithm(
        scenarios,
        initial_binary_vectors,
        problem_data,
        K,
        typemax(Int);
        evaluate_cost       = eval_cost_fn,
        build_pricing_model = build_pricing_model_AF_KS_r,
        calculate_m_values  = calculate_m_values_KS_r,
        evaluate_cost_batch = eval_batch_fn,
        pricing_type        = 2,
        use_solution_pool   = true,
        total_work_budget   = total_work_budget,
        opt_worklimit       = 300.0,
        budget_type         = budget_type,
        total_time_budget_s = total_time_budget_s,
        opt_time_limit_s    = opt_time_limit_s,
        master_log_file     = master_log_file,
        pricing_log_file    = pricing_log_file,
        convergence_tol     = 0.01
    )

    avg_profit_lp = -results["final_objective_lp"]
    avg_profit_ip = -results["final_objective_ip"]

    println("\n" * "="^70)
    println("COLUMN GENERATION RECOURSE RESULTS")
    println("="^70)
    println("Status              : $(results["status"])")
    println("Iterations          : $(results["iterations"])")
    @printf("Avg recourse profit (LP) : %.4f\n", avg_profit_lp)
    @printf("Avg recourse profit (IP) : %.4f\n", avg_profit_ip)
    println("Solutions added     : $(results["total_solutions_added"])")
    println("Master work units   : $(round(results["total_master_work_units"], digits=2))")
    println("Pricing work units  : $(round(results["total_pricing_work_units"], digits=2))")
    println("Master runtime  (s) : $(round(get(results, "total_master_runtime", 0.0),  digits=4))")
    println("Pricing runtime (s) : $(round(get(results, "total_pricing_runtime", 0.0), digits=4))")
    println("Update  runtime (s) : $(round(get(results, "total_update_runtime", 0.0),  digits=4))")
    println("Total Gurobi runtime: $(round(get(results, "total_runtime", 0.0),         digits=4)) s")
    println("="^70)

    # ── Save results ──────────────────────────────────────────────────────────
    # CCG_RESULTS_DIR redirects output away from the canonical tree so a sweep
    # can be re-run without overwriting existing JSONs. Unset => unchanged.
    results_dir = get(ENV, "CCG_RESULTS_DIR",
                      joinpath(project_root, "Results", "Knapsack", "CG", "Recourse", problem_type_str))
    mkpath(results_dir)

    elapsed = time() - start_time

    summary = Dict(
        "instance"                 => basename(instance_file),
        "problem_type"             => problem_type_str,
        "n"                        => n,
        "S"                        => S,
        "K"                        => K,
        "L"                        => L,
        "pool_file"                => basename(pool_file),
        "penalty"                  => instance_alpha,
        "k_multiplier"             => k_multiplier,
        "status"                   => results["status"],
        "iterations"               => results["iterations"],
        "total_solutions_added"    => results["total_solutions_added"],
        "avg_profit_lp"            => avg_profit_lp,
        "avg_profit_ip"            => avg_profit_ip,
        "total_work_units"         => get(results, "total_work_units", nothing),
        "total_master_work_units"  => results["total_master_work_units"],
        "total_pricing_work_units" => results["total_pricing_work_units"],
        "total_update_work_units"  => results["total_update_work_units"],
        "total_runtime"            => get(results, "total_runtime", nothing),
        "total_master_runtime"     => get(results, "total_master_runtime", nothing),
        "total_pricing_runtime"    => get(results, "total_pricing_runtime", nothing),
        "total_update_runtime"     => get(results, "total_update_runtime", nothing),
        "termination_iteration"    => get(results, "termination_iteration", results["iterations"]),
        "elapsed_seconds"          => elapsed,
        # Farley/Lasdon LP-bound inputs (paper eq:ccg-lp-bound). Populated by
        # ColumnGenerationCore.jl; captured here so post-hoc gap computation
        # doesn't need to re-parse stdout logs.
        "final_objective_lp"       => get(results, "final_objective_lp", nothing),
        "final_dual_mu"            => get(results, "final_dual_mu",      nothing),
        "final_pricing_ub"         => get(results, "final_pricing_ub",   nothing),
        "selected_binary_vectors"  => let bv = get(results, "binary_vectors", nothing),
                                          si = get(results, "selected_solutions", nothing)
            (bv === nothing || si === nothing) ? nothing : [bv[i] for i in si]
        end,
    )

    out_file  = joinpath(results_dir, "cg_kafr_$(inst_tag)_K$(K)_L$(L)_$(mode_tag).json")
    iter_file = joinpath(results_dir, "cg_kafr_iter_$(inst_tag)_K$(K)_L$(L)_$(mode_tag).json")

    _write_json_kafr(out_file,  summary)
    _write_json_kafr(iter_file, get(results, "iteration_details", []))

    println("\nResults saved to : $out_file")
    println("Iterations saved : $iter_file")
    @printf("\nElapsed time     : %.2f seconds (%.2f minutes)\n", elapsed, elapsed / 60)
end
