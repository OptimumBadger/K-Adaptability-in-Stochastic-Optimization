# CG_SF_KnapsackRecourse.jl
# Entry point for Knapsack (KS/MK) Column Generation — Subset Formulation, Recourse variant
#
# Usage:
#   julia CG_SF_KnapsackRecourse.jl <problem_type> <instance_file> <K> \
#         [ws_file] [work_budget] [pricing_type] [initial_subsets_file]
#
#   problem_type        : KS | MK
#   instance_file       : path to instance txt
#   K                   : number of subsets to select
#   ws_file             : path to WS binary vectors, or 'none' (default: none)
#   work_budget         : total Gurobi work unit cap (default 30000.0)
#   pricing_type        : 1 (Big-M + q) | 2 (copy-variable, default)
#   initial_subsets_file: subset membership file from Create_Partitions_Knapsack.jl
#
# Capacity constraints are soft (per-instance α penalty per unit excess,
# resolved via get_alpha_for_file from the instance filename).
# Results saved to Results/Knapsack/CG_SF/{KS|MK}_r/

using Printf
using Dates
using Statistics

include("KnapsackRecourseAF.jl")     # decoders, readers, ColumnGenerationCore, PENALTY_R
include("SubsetFormulation.jl")       # SF master problem
include("KnapsackRecourseSF.jl")      # SF recourse pricing + subset cost functions

# =============================================================================
# JSON HELPERS
# =============================================================================

function _json_escape_ksfr(v::String)
    return "\"" * replace(v, "\\" => "\\\\", "\"" => "\\\"", "\n" => "\\n", "\t" => "\\t") * "\""
end

function _json_val_ksfr(x)
    if x === nothing;         return "null"
    elseif x isa Bool;        return x ? "true" : "false"
    elseif x isa Integer;     return string(x)
    elseif x isa AbstractFloat
        (isnan(x) || !isfinite(x)) && return "null"
        return string(x)
    elseif x isa String;      return _json_escape_ksfr(x)
    elseif x isa AbstractVector
        return "[" * join([_json_val_ksfr(v) for v in x], ", ") * "]"
    elseif x isa Dict
        items = [_json_escape_ksfr(string(k)) * ": " * _json_val_ksfr(v) for (k, v) in x]
        return "{" * join(items, ", ") * "}"
    else
        return _json_escape_ksfr(string(x))
    end
end

function _write_json_ksfr(path::String, data)
    open(path, "w") do io
        write(io, _json_val_ksfr(data))
        write(io, "\n")
    end
end

# =============================================================================
# CLI
# =============================================================================

function _load_initial_subsets_ksfr(path::String)
    subsets = Vector{Vector{Int}}()
    open(path) do f
        for line in eachline(f)
            line = strip(line)
            isempty(line) && continue
            push!(subsets, parse.(Int, split(line)))
        end
    end
    return subsets
end

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) < 3
        println("Usage: julia CG_SF_KnapsackRecourse.jl <problem_type> <instance_file> <K> [ws_file] [work_budget] [pricing_type] [initial_subsets_file]")
        println("  problem_type        : KS | MK")
        println("  instance_file       : path to instance txt")
        println("  K                   : number of subsets to select")
        println("  ws_file             : path to WS binary vectors, or 'none' (default: none)")
        println("  work_budget         : total work unit cap (default 30000.0)")
        println("  pricing_type        : 1 (Big-M+q) | 2 (copy-variable, default)")
        println("  initial_subsets_file: subset membership file from Create_Partitions_Knapsack.jl")
        println()
        println("Examples:")
        println("  julia CCG/CG_SF_KnapsackRecourse.jl KS Knapsack/instances/KS/KS_n10_S10_1.txt 2")
        println("  julia CCG/CG_SF_KnapsackRecourse.jl KS Knapsack/instances/KS/KS_n10_S10_1.txt 2 none 30000 2 Samples/Knapsack/instances/InitialSubsets/KS/KS_n10_S10_1_K2.txt")
        exit(1)
    end

    problem_type_str     = uppercase(strip(ARGS[1]))
    problem_type         = problem_type_str == "KS" ? :KS : :MK
    instance_file        = ARGS[2]
    K                    = parse(Int, ARGS[3])
    ws_file              = length(ARGS) >= 4 ? ARGS[4] : "none"
    total_work_budget    = length(ARGS) >= 5 ? parse(Float64, ARGS[5]) : 30000.0
    pricing_type         = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 2
    initial_subsets_file = length(ARGS) >= 7 ? ARGS[7] : nothing

    instance_alpha = get_alpha_for_file(problem_type, basename(instance_file))

    println("="^70)
    println("COLUMN GENERATION SF RECOURSE — KNAPSACK  ($problem_type_str)")
    println("="^70)
    println("Instance     : $(basename(instance_file))")
    println("K            : $K")
    println("WS file      : $(ws_file == "none" ? "none" : basename(ws_file))")
    println("Work budget  : $total_work_budget")
    println("Pricing type : $pricing_type")
    println("Init subsets : $(initial_subsets_file !== nothing ? basename(initial_subsets_file) : "singletons")")
    println("Penalty (α)  : $instance_alpha")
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

    # ── Load WS binary vectors (for gap computation, optional) ────────────────
    avg_ws_profit = NaN
    if ws_file != "none"
        if !isfile(ws_file)
            error("WS binary vectors file not found: $ws_file")
        end
        ws_binary_vectors = load_binary_vectors(ws_file)
        println("Loaded $(length(ws_binary_vectors)) WS binary vectors")
        ws_profits_vec = if problem_type == :KS
            compute_ws_profits_KS(n, S, profits, weights, capacities, ws_binary_vectors)
        else
            compute_ws_profits_MK(n, S, profits, weights, capacities, ws_binary_vectors)
        end
        avg_ws_profit = mean(ws_profits_vec)
        @printf("WS avg profit : %.4f\n\n", avg_ws_profit)
    else
        println("WS gap skipped (no ws_file provided)\n")
    end

    # ── Encode scenarios ──────────────────────────────────────────────────────
    scenarios = if problem_type == :KS
        encode_scenarios_KS_r(profits, weights, capacities, n, S)
    else
        encode_scenarios_MK_r(profits, weights, capacities, n, S)
    end

    # ── Problem data ──────────────────────────────────────────────────────────
    problem_data = Dict{String, Any}(
        "n"            => n,
        "problem_type" => problem_type,
        "dims"         => MK_DIMS,
        "S"            => S,
        "K"            => K,
        "instance"     => instance_file
    )

    # ── Build initial subsets ─────────────────────────────────────────────────
    initial_subsets = if initial_subsets_file !== nothing
        subs = _load_initial_subsets_ksfr(initial_subsets_file)
        println("Loaded $(length(subs)) initial subsets from $(basename(initial_subsets_file))")
        subs
    else
        Vector{Vector{Int}}()
    end

    # Always include the full-set subset — x=0 is a feasible certificate for it.
    full_set = ones(Int, S)
    if !any(sub == full_set for sub in initial_subsets)
        push!(initial_subsets, full_set)
        println("Added full-set subset (x=0 certificate)")
    end

    # ── Dispatchers ───────────────────────────────────────────────────────────
    eval_cost_fn  = problem_type == :KS ? evaluate_subset_cost_KS_r  : evaluate_subset_cost_MK_r

    # ── Log files ─────────────────────────────────────────────────────────────
    logs_dir = joinpath(@__DIR__, "logs")
    isdir(logs_dir) || mkpath(logs_dir)
    ts = Dates.format(now(), "YYYYmmdd_HHMMSS")
    master_log_file  = joinpath(logs_dir, "CG_SFr_$(problem_type_str)_$(inst_tag)_K$(K)_pt$(pricing_type)_master_$(ts).log")
    pricing_log_file = joinpath(logs_dir, "CG_SFr_$(problem_type_str)_$(inst_tag)_K$(K)_pt$(pricing_type)_pricing_$(ts).log")

    for lf in [master_log_file, pricing_log_file]
        open(lf, "w") do file
            println(file, "="^70)
            println(file, "CG SF RECOURSE KNAPSACK — $problem_type_str   $(basename(instance_file))   K=$K")
            println(file, "Started: $(now())")
            println(file, "="^70)
        end
    end
    println("Logs:")
    println("  Master  : $master_log_file")
    println("  Pricing : $pricing_log_file")
    println()

    # ── Run SF CG ─────────────────────────────────────────────────────────────
    results = sf_column_generation_algorithm(
        scenarios,
        initial_subsets,
        problem_data,
        K,
        typemax(Int);
        evaluate_subset_cost       = eval_cost_fn,
        evaluate_subset_cost_batch = nothing,   # individual evaluation (no batch for recourse)
        build_pricing_model        = build_pricing_model_SF_KS_r,
        pricing_type               = pricing_type,
        use_solution_pool          = true,
        total_work_budget          = total_work_budget,
        opt_worklimit              = DEFAULT_OPT_WORKLIMIT,
        master_log_file            = master_log_file,
        pricing_log_file           = pricing_log_file
    )

    # ── Compute profits and gap ────────────────────────────────────────────────
    # f(A) = -total_recourse_profit_for_A (unscaled); divide by S for average.
    avg_profit_lp = -results["final_objective_lp"] / S
    avg_profit_ip = -get(results, "final_objective_ip", -Inf) / S
    gap_pct = (!isnan(avg_ws_profit) && avg_ws_profit > 0) ?
              (avg_ws_profit - avg_profit_ip) / avg_ws_profit * 100 : NaN

    println("\n" * "="^70)
    println("COLUMN GENERATION SF RECOURSE RESULTS")
    println("="^70)
    println("Status              : $(results["status"])")
    println("Iterations          : $(results["iterations"])")
    @printf("Avg profit  (LP)    : %.4f\n", avg_profit_lp)
    @printf("Avg profit  (IP)    : %.4f\n", avg_profit_ip)
    println("WS avg profit       : $(isnan(avg_ws_profit) ? "N/A" : @sprintf("%.4f", avg_ws_profit))")
    println("Gap (WS−IP)/WS      : $(isnan(gap_pct) ? "N/A" : @sprintf("%.2f%%", gap_pct))")
    println("Subsets added       : $(results["total_subsets_added"])")
    total_wu = results["total_master_work_units"] + results["total_pricing_work_units"] + results["total_update_work_units"]
    total_rt = get(results, "total_master_runtime",  0.0) +
               get(results, "total_pricing_runtime", 0.0) +
               get(results, "total_update_runtime",  0.0)
    println("Master work units   : $(round(results["total_master_work_units"], digits=2))")
    println("Pricing work units  : $(round(results["total_pricing_work_units"], digits=2))")
    println("Master runtime  (s) : $(round(get(results, "total_master_runtime", 0.0),  digits=4))")
    println("Pricing runtime (s) : $(round(get(results, "total_pricing_runtime", 0.0), digits=4))")
    println("Update  runtime (s) : $(round(get(results, "total_update_runtime", 0.0),  digits=4))")
    println("Total Gurobi runtime: $(round(total_rt, digits=4)) s")
    println("="^70)

    # ── Save results ──────────────────────────────────────────────────────────
    results_dir = joinpath(project_root, "Results", "Knapsack", "CG_SF", "$(problem_type_str)_r")
    mkpath(results_dir)

    elapsed = time() - start_time

    summary = Dict(
        "instance"                 => basename(instance_file),
        "problem_type"             => problem_type_str * "_r",
        "n"                        => n,
        "S"                        => S,
        "K"                        => K,
        "pricing_type"             => pricing_type,
        "initial_subsets_file"     => initial_subsets_file !== nothing ? basename(initial_subsets_file) : nothing,
        "penalty"                  => instance_alpha,
        "status"                   => results["status"],
        "iterations"               => results["iterations"],
        "total_subsets_added"      => results["total_subsets_added"],
        "avg_profit_lp"            => avg_profit_lp,
        "avg_profit_ip"            => avg_profit_ip,
        "avg_ws_profit"            => avg_ws_profit,
        "gap_pct"                  => gap_pct,
        "final_dual_mu"            => get(results, "final_dual_mu",    nothing),
        "final_pricing_ub"         => get(results, "final_pricing_ub", nothing),
        "total_work_units"         => total_wu,
        "total_master_work_units"  => results["total_master_work_units"],
        "total_pricing_work_units" => results["total_pricing_work_units"],
        "total_update_work_units"  => results["total_update_work_units"],
        "total_runtime"            => total_rt,
        "total_master_runtime"     => get(results, "total_master_runtime", nothing),
        "total_pricing_runtime"    => get(results, "total_pricing_runtime", nothing),
        "total_update_runtime"     => get(results, "total_update_runtime", nothing),
        "elapsed_seconds"          => elapsed
    )

    # Per-iteration detail table (AF-equivalent schema, plus dual_lambda).
    iteration_details = Vector{Dict{String, Any}}()
    master_map = Dict{Int, Any}()
    for row in get(results, "iteration_master_data", []); master_map[row.iteration] = row; end
    pricing_map = Dict{Int, Any}()
    for row in get(results, "iteration_pricing_data", []); pricing_map[row.iteration] = row; end
    columns_map = Dict{Int, Any}()
    for row in get(results, "iteration_columns_data", []); columns_map[row.iteration] = row; end
    iterations = sort(collect(union(keys(master_map), keys(pricing_map), keys(columns_map))))
    for it in iterations
        m = get(master_map, it, nothing)
        p = get(pricing_map, it, nothing)
        c = get(columns_map, it, nothing)
        mwu = m === nothing ? 0.0 : Float64(get(m, :master_work_units, 0.0))
        pwu = p === nothing ? 0.0 : Float64(get(p, :pricing_work_units, 0.0))
        uwu = c === nothing ? 0.0 : Float64(get(c, :update_work_units, 0.0))
        mrt = m === nothing ? 0.0 : Float64(get(m, :master_runtime, 0.0))
        prt = p === nothing ? 0.0 : Float64(get(p, :pricing_runtime, 0.0))
        urt = c === nothing ? 0.0 : Float64(get(c, :update_runtime, 0.0))
        push!(iteration_details, Dict{String,Any}(
            "iteration"              => it,
            "solutions_added"        => c === nothing ? nothing : c.num_added,
            "master_work_units"      => mwu,
            "pricing_work_units"     => pwu,
            "update_work_units"      => uwu,
            "total_work_units"       => mwu + pwu + uwu,
            "master_runtime"         => mrt,
            "pricing_runtime"        => prt,
            "update_runtime"         => urt,
            "total_runtime"          => mrt + prt + urt,
            "master_objective"       => m === nothing ? nothing : m.master_obj,
            "dual_lambda"            => p === nothing ? nothing : get(p, :dual_lambda, nothing),
            "dual_mu"                => p === nothing ? nothing : get(p, :dual_mu, nothing),
            "pricing_objective"      => p === nothing ? nothing : p.obj_pricing,
            "pricing_ub"             => p === nothing ? nothing : get(p, :pricing_ub, nothing),
            "lp_lb"                  => p === nothing ? nothing : get(p, :lp_lb, nothing),
            "lp_gap_pct"             => p === nothing ? nothing : get(p, :lp_gap_pct, nothing),
            "branch_and_bound_nodes" => p === nothing ? nothing : get(p, :pricing_nodes, nothing),
            "phase1_status"          => p === nothing ? nothing : get(p, :phase1_status, "unknown"),
            "phase2"                 => p === nothing ? nothing : get(p, :phase2, "unknown"),
        ))
    end

    out_file  = joinpath(results_dir, "cg_sfr_$(inst_tag)_K$(K)_pt$(pricing_type).json")
    iter_file = joinpath(results_dir, "cg_sfr_iter_$(inst_tag)_K$(K)_pt$(pricing_type).json")
    _write_json_ksfr(out_file,  summary)
    _write_json_ksfr(iter_file, iteration_details)

    println("\nResults saved to    : $out_file")
    println("Iterations saved to : $iter_file")
    @printf("\nElapsed time        : %.2f seconds (%.2f minutes)\n", elapsed, elapsed / 60)
end
