# Compact_KnapsackRecourse.jl
# Recourse compact formulations for Stochastic Knapsack (KS) and Multidimensional Knapsack (MK).
# Capacity constraints are relaxed — violations are penalised at PENALTY per unit excess.
#
# Formulation 1 — Compact recourse (bilinear):
#   Same as Compact_Knapsack F1 but C2 replaced by excess variable e[s] >= 0.
# Formulation 2 — New Compact recourse (linearised):
#   Same as Compact_Knapsack F2 but C2 on q replaced by excess variable e[s] >= 0.
#
# Usage (CLI):
#   julia Compact/Compact_KnapsackRecourse.jl <problem_type> <instance_file> <K> [formulation] [work_limit]
#   problem_type : KS | MK
#   formulation  : 1 (Compact recourse, default) | 2 (New Compact recourse)
#   work_limit   : Gurobi work units (default 600)

using JuMP, Gurobi
using MathOptInterface
const MOI = MathOptInterface
using Printf
using Statistics
using Dates

const script_dir_r   = @__DIR__
const project_root_r = dirname(script_dir_r)

include(joinpath(project_root_r, "Knapsack", "Heuristic", "Evaluation_Phase.jl"))
include(joinpath(project_root_r, "Knapsack", "RecoursePenalty.jl"))

# Fallback penalty if the instance filename can't be parsed (kept for back-compat
# with any callers that bypass `_resolve_alpha`; live solves use per-instance α
# via `get_alpha_for_file`).
const PENALTY = 2.0

# Resolve recourse penalty α for an instance file.
# `problem_type` must be :KS or :MK; instance filename is parsed for n and inst.
function _resolve_alpha(instance_file::String, problem_type::Symbol)
    try
        return get_alpha_for_file(problem_type, basename(instance_file))
    catch
        return PENALTY
    end
end

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

function get_work_units_r(model)
    try; return MOI.get(backend(model), Gurobi.ModelAttribute("Work")); catch; return 0.0; end
end

function get_gurobi_runtime_r(model)
    try; return MOI.get(backend(model), Gurobi.ModelAttribute("Runtime")); catch; return 0.0; end
end

function save_json_recourse(path::String, data::Dict)
    mkpath(dirname(path))
    open(path, "w") do f
        entries = [json_escape_ev(string(k)) * ": " * json_value_ev(v)
                   for (k, v) in sort(collect(data), by=x->string(x[1]))]
        println(f, "{" * join(["  " * e for e in entries], ",\n") * "\n}")
    end
end

function _print_cluster_summary_r(x_val, w_val, n, K, S)
    println("\nCluster summary:")
    for k in 1:K
        items = [i for i in 1:n if x_val[i,k] > 0.5]
        scens = [s for s in 1:S if w_val[k,s] > 0.5]
        println("  Cluster $k : items=$items  |  $(length(scens)) scenarios")
    end
end

"""
Return Gurobi's achieved relative MIP gap in %, i.e. |bound − obj| / max(1e-10, |obj|) * 100.
Returns `nothing` if the bound is unavailable / non-finite.
"""
function _mip_gap_pct_r(model, obj::Float64)
    bound = try
        objective_bound(model)
    catch
        return nothing
    end
    (bound === nothing || !isfinite(bound)) && return nothing
    return abs(bound - obj) / max(1e-10, abs(obj)) * 100
end

function _save_results_r(formulation::String, problem_type::Symbol,
                          instance_file::String, n::Int, S::Int, K::Int,
                          obj::Float64, gap_pct, t_solve::Float64,
                          work_limit::Float64, status, work_units::Float64,
                          penalty::Float64, gurobi_runtime::Float64)
    inst_tag = splitext(basename(instance_file))[1]
    type_str = string(problem_type)
    out_dir  = joinpath(project_root_r, "Results", "Knapsack", "Compact", "Recourse", type_str)
    mkpath(out_dir)
    out_file = joinpath(out_dir, "$(formulation)_$(inst_tag)_K$(K).json")

    data = Dict(
        "formulation"    => formulation,
        "problem_type"   => type_str,
        "instance"       => basename(instance_file),
        "n"              => n,
        "S"              => S,
        "K"              => K,
        "penalty"        => penalty,
        "objective"      => obj,
        "ws_avg_profit"  => "null",
        "gap_pct"        => gap_pct === nothing ? "null" : gap_pct,
        "solve_time_s"   => t_solve,
        "gurobi_runtime" => gurobi_runtime,
        "work_limit"     => work_limit,
        "termination"    => string(status),
        "work_units"     => work_units
    )
    save_json_recourse(out_file, data)
    println("\nResults saved to: $out_file")
end

# =============================================================================
# FORMULATION 1 — COMPACT RECOURSE (BILINEAR)
# =============================================================================
# Variables : x[i,k] ∈ {0,1}  (item i in cluster k)
#             w[k,s] ∈ {0,1}  (scenario s → cluster k)
#             y[k,s]   >= 0   (KS: y^{is} — recourse for cluster k, scenario s)
#             y[k,s,d] >= 0   (MK: y_j^{is} — recourse per dimension d)
# Objective : Max (1/S) [ Σ_{k,s,i} profits[s][i]·w[k,s]·x[i,k]
#                        − PENALTY · Σ_{k,s} y[k,s]·w[k,s] ]          (KS)
#           : Max (1/S) [ Σ_{k,s,i} profits[s][i]·w[k,s]·x[i,k]
#                        − PENALTY · Σ_{k,s,d} y[k,s,d]·w[k,s] ]      (MK)
# C1        : Σ_k w[k,s] = 1                                            ∀ s
# C_excess (KS) : y[k,s] >= Σ_i weights[s][i]·x[i,k] − cap[s] − M_s·(1−w[k,s])  ∀ k,s
# C_excess (MK) : y[k,s,d] >= Σ_i weights[s][d,i]·x[i,k] − cap[s][d] − M_sd·(1−w[k,s])  ∀ k,s,d
# =============================================================================

function solve_compact_knapsack_recourse(
        instance_file::String,
        K::Int,
        problem_type::Symbol;
        work_limit::Float64 = 600.0,
        log_dir::String = joinpath(project_root_r, "Results", "Knapsack", "Compact", "Recourse", "logs")
)
    α = _resolve_alpha(instance_file, problem_type)

    println("="^70)
    println("COMPACT RECOURSE FORMULATION (bilinear) — $(problem_type)  α=$α")
    println("Instance : $(basename(instance_file))   K=$K   WL=$(work_limit)")
    println("="^70)

    local n, S, profits, weights, capacities
    if problem_type == :KS
        n, S, profits, weights, capacities = read_ks_instance(instance_file)
    else
        n, S, profits, weights, capacities = read_mk_instance(instance_file)
    end
    println("n=$n  S=$S")

    inst_tag = splitext(basename(instance_file))[1]
    mkpath(log_dir)
    ts       = Dates.format(now(), "YYYYmmdd_HHMMSS")
    log_file = joinpath(log_dir, "compact_recourse_$(inst_tag)_K$(K)_$(ts).log")

    model = Model(Gurobi.Optimizer)
    set_optimizer_attribute(model, "WorkLimit",  work_limit)
    set_optimizer_attribute(model, "OutputFlag", 1)
    set_optimizer_attribute(model, "LogFile",    log_file)
    println("Log : $log_file")

    @variable(model, x[1:n, 1:K], Bin)
    @variable(model, w[1:K, 1:S], Bin)

    # C1 — each scenario in exactly one cluster
    for s in 1:S
        @constraint(model, sum(w[k,s] for k in 1:K) == 1)
    end

    if problem_type == :KS
        @variable(model, y[1:K, 1:S] >= 0)

        # C_excess: y[k,s] >= violation when cluster k is assigned to scenario s
        for s in 1:S
            M_s = sum(weights[s])
            for k in 1:K
                @constraint(model,
                    y[k,s] >= sum(weights[s][i] * x[i,k] for i in 1:n)
                              - capacities[s] - M_s * (1 - w[k,s]))
            end
        end

        @objective(model, Max, (1.0/S) * (
            sum(profits[s][i] * w[k,s] * x[i,k] for s in 1:S, k in 1:K, i in 1:n)
            - α * sum(y[k,s] * w[k,s] for k in 1:K, s in 1:S)
        ))
    else
        @variable(model, y[1:K, 1:S, 1:MK_DIMS] >= 0)

        for s in 1:S, d in 1:MK_DIMS
            M_sd = sum(weights[s][d, :])
            for k in 1:K
                @constraint(model,
                    y[k,s,d] >= sum(weights[s][d,i] * x[i,k] for i in 1:n)
                                - capacities[s][d] - M_sd * (1 - w[k,s]))
            end
        end

        @objective(model, Max, (1.0/S) * (
            sum(profits[s][i] * w[k,s] * x[i,k] for s in 1:S, k in 1:K, i in 1:n)
            - α * sum(y[k,s,d] * w[k,s] for k in 1:K, s in 1:S, d in 1:MK_DIMS)
        ))
    end

    println("Variables : $(num_variables(model))")
    println("Solving...")

    t0 = time()
    optimize!(model)
    t_solve        = time() - t0
    gurobi_runtime = get_gurobi_runtime_r(model)
    work_units     = get_work_units_r(model)
    status         = termination_status(model)

    @printf("\nStatus         : %s\n", status)
    @printf("Solve time (s) : %.2f\n", t_solve)
    @printf("Gurobi runtime : %.2f s\n", gurobi_runtime)
    @printf("Work units     : %.4f\n",   work_units)

    has_values(model) || (println("No solution found."); return nothing)

    obj = objective_value(model)
    @printf("Objective      : %.4f\n", obj)

    _print_cluster_summary_r(value.(x), value.(w), n, K, S)

    gap_pct = _mip_gap_pct_r(model, obj)
    _save_results_r("compact_recourse", problem_type, instance_file, n, S, K,
                    obj, gap_pct, t_solve, work_limit, status, work_units, α, gurobi_runtime)

    return obj, work_units, value.(x), value.(w)
end

# =============================================================================
# FORMULATION 2 — NEW COMPACT RECOURSE (LINEARISED)
# =============================================================================
# Variables : x[i,k] ∈ {0,1}  (item i in cluster k)
#             q[i,s]           (item i used in scenario s — linearisation)
#             w[k,s] ∈ {0,1}  (scenario s → cluster k)
#             y[s]   >= 0     (KS: y^s — recourse for scenario s)
#             y[s,d] >= 0     (MK: y_j^s — recourse per dimension d)
# Objective : Max (1/S) [ Σ_{s,i} profits[s][i]·q[i,s] − PENALTY·Σ_s y[s] ]       (KS)
#           : Max (1/S) [ Σ_{s,i} profits[s][i]·q[i,s] − PENALTY·Σ_{s,d} y[s,d] ] (MK)
# C1        : Σ_k w[k,s] = 1                                    ∀ s
# C_excess (KS) : y[s] >= Σ_i weights[s][i]·q[i,s] − cap[s]    ∀ s
# C_excess (MK) : y[s,d] >= Σ_i weights[s][d,i]·q[i,s] − cap[s][d]  ∀ s,d
# C3        : x[i,k] − q[i,s] >= w[k,s] − 1                    ∀ i,k,s
#             x[i,k] − q[i,s] <= 1 − w[k,s]                    ∀ i,k,s
# =============================================================================

function solve_new_compact_knapsack_recourse(
        instance_file::String,
        K::Int,
        problem_type::Symbol;
        work_limit::Float64 = 600.0,
        log_dir::String = joinpath(project_root_r, "Results", "Knapsack", "Compact", "Recourse", "logs")
)
    α = _resolve_alpha(instance_file, problem_type)

    println("="^70)
    println("NEW COMPACT RECOURSE FORMULATION (linearised) — $(problem_type)  α=$α")
    println("Instance : $(basename(instance_file))   K=$K   WL=$(work_limit)")
    println("="^70)

    local n, S, profits, weights, capacities
    if problem_type == :KS
        n, S, profits, weights, capacities = read_ks_instance(instance_file)
    else
        n, S, profits, weights, capacities = read_mk_instance(instance_file)
    end
    println("n=$n  S=$S")

    inst_tag = splitext(basename(instance_file))[1]
    mkpath(log_dir)
    ts       = Dates.format(now(), "YYYYmmdd_HHMMSS")
    log_file = joinpath(log_dir, "new_compact_recourse_$(inst_tag)_K$(K)_$(ts).log")

    model = Model(Gurobi.Optimizer)
    set_optimizer_attribute(model, "WorkLimit",  work_limit)
    set_optimizer_attribute(model, "OutputFlag", 1)
    set_optimizer_attribute(model, "LogFile",    log_file)
    println("Log : $log_file")

    @variable(model, x[1:n, 1:K], Bin)
    @variable(model, q[1:n, 1:S])
    @variable(model, w[1:K, 1:S], Bin)

    # C1 — each scenario in exactly one cluster
    for s in 1:S
        @constraint(model, sum(w[k,s] for k in 1:K) == 1)
    end

    # C3 — cluster consistency: q[i,s] = x[i,k] for assigned cluster k
    for i in 1:n, k in 1:K, s in 1:S
        @constraint(model, x[i,k] - q[i,s] >= w[k,s] - 1)
        @constraint(model, x[i,k] - q[i,s] <= 1 - w[k,s])
    end

    if problem_type == :KS
        @variable(model, y[1:S] >= 0)

        for s in 1:S
            @constraint(model,
                y[s] >= sum(weights[s][i] * q[i,s] for i in 1:n) - capacities[s])
        end

        @objective(model, Max, (1.0/S) * (
            sum(profits[s][i] * q[i,s] for s in 1:S, i in 1:n)
            - α * sum(y[s] for s in 1:S)
        ))
    else
        @variable(model, y[1:S, 1:MK_DIMS] >= 0)

        for s in 1:S, d in 1:MK_DIMS
            @constraint(model,
                y[s,d] >= sum(weights[s][d,i] * q[i,s] for i in 1:n) - capacities[s][d])
        end

        @objective(model, Max, (1.0/S) * (
            sum(profits[s][i] * q[i,s] for s in 1:S, i in 1:n)
            - α * sum(y[s,d] for s in 1:S, d in 1:MK_DIMS)
        ))
    end

    println("Variables : $(num_variables(model))")
    println("Solving...")

    t0 = time()
    optimize!(model)
    t_solve        = time() - t0
    gurobi_runtime = get_gurobi_runtime_r(model)
    work_units     = get_work_units_r(model)
    status         = termination_status(model)

    @printf("\nStatus         : %s\n", status)
    @printf("Solve time (s) : %.2f\n", t_solve)
    @printf("Gurobi runtime : %.2f s\n", gurobi_runtime)
    @printf("Work units     : %.4f\n",   work_units)

    has_values(model) || (println("No solution found."); return nothing)

    obj = objective_value(model)
    @printf("Objective      : %.4f\n", obj)

    _print_cluster_summary_r(value.(x), value.(w), n, K, S)

    gap_pct = _mip_gap_pct_r(model, obj)
    _save_results_r("new_compact_recourse", problem_type, instance_file, n, S, K,
                    obj, gap_pct, t_solve, work_limit, status, work_units, α, gurobi_runtime)

    return obj, work_units, value.(x), value.(q), value.(w)
end

# =============================================================================
# CLI
# =============================================================================

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) < 3
        println("Usage: julia Compact/Compact_KnapsackRecourse.jl <problem_type> <instance_file> <K> [formulation] [work_limit]")
        println("  problem_type : KS | MK")
        println("  instance_file: path to instance txt")
        println("  K            : number of clusters/policies")
        println("  formulation  : 1=Compact recourse bilinear (default)  2=New Compact recourse linearised")
        println("  work_limit   : Gurobi work units (default 600)")
        println("\nExample:")
        println("  julia Compact/Compact_KnapsackRecourse.jl KS Knapsack/instances/KS/KS_n10_S10_1.txt 2")
        println("  julia Compact/Compact_KnapsackRecourse.jl MK Knapsack/instances/MK/MK_n10_S10_1.txt 3 2 600")
        exit(1)
    end

    problem_type  = Symbol(ARGS[1])
    instance_file = ARGS[2]
    K             = parse(Int,     ARGS[3])
    formulation   = length(ARGS) >= 4 ? parse(Int,     ARGS[4]) : 1
    work_limit    = length(ARGS) >= 5 ? parse(Float64, ARGS[5]) : 600.0

    if formulation == 1
        solve_compact_knapsack_recourse(instance_file, K, problem_type;
            work_limit=work_limit)
    elseif formulation == 2
        solve_new_compact_knapsack_recourse(instance_file, K, problem_type;
            work_limit=work_limit)
    else
        println("Invalid formulation $formulation. Use 1 or 2.")
        exit(1)
    end
end
