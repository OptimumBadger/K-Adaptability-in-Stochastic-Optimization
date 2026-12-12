# Compact_Knapsack.jl
# Compact formulations for Stochastic Knapsack (KS) and Multidimensional Knapsack (MK)
#
# Formulation 1 — Compact (bilinear)  : w[k,s] * x[i,k] in objective, NonConvex=2
# Formulation 2 — New Compact (linear): q[i,s] linearisation variable, fully linear MIP
#
# Usage (CLI):
#   julia Compact_Knapsack.jl <problem_type> <instance_file> <K> [formulation] [work_limit]
#   problem_type : KS | MK
#   formulation  : 1 (Compact, default) | 2 (New Compact)
#   work_limit   : Gurobi work units (default 12000)

using JuMP, Gurobi
using MathOptInterface
const MOI = MathOptInterface
using Printf
using Statistics
using Dates

const script_dir   = @__DIR__
const project_root = dirname(script_dir)

include(joinpath(project_root, "Knapsack", "Heuristic", "Evaluation_Phase.jl"))

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
function get_work_units(model)
    try; return MOI.get(backend(model), Gurobi.ModelAttribute("Work")); catch; return 0.0; end
end

function save_json_compact(path::String, data::Dict)
    mkpath(dirname(path))
    open(path, "w") do f
        entries = [json_escape_ev(string(k)) * ": " * json_value_ev(v)
                   for (k, v) in sort(collect(data), by=x->string(x[1]))]
        println(f, "{" * join(["  " * e for e in entries], ",\n") * "\n}")
    end
end

# =============================================================================
# FORMULATION 1 — COMPACT (BILINEAR)
# =============================================================================
# Variables : x[i,k] ∈ {0,1}  (item i in cluster k)
#             w[k,s] ∈ {0,1}  (scenario s → cluster k)
# Objective : Max (1/S) Σ_{k,s,i} profits[s][i] · w[k,s] · x[i,k]
# C1        : Σ_k w[k,s] = 1                                ∀ s
# C2 (KS)   : Σ_i weights[s][i]·x[i,k] ≤ cap[s] + M_s·(1−w[k,s])   ∀ k,s
# C2 (MK)   : same per dimension d
# =============================================================================

function solve_compact_knapsack(
        instance_file::String,
        K::Int,
        problem_type::Symbol;
        work_limit::Float64 = 12000.0,
        ws_binary_file::Union{String,Nothing} = nothing,
        log_dir::String = joinpath(project_root, "Results", "Knapsack", "Compact", "logs")
)
    println("="^70)
    println("COMPACT FORMULATION (bilinear) — $(problem_type)")
    println("Instance : $(basename(instance_file))   K=$K   WL=$(work_limit)")
    println("="^70)

    # Load instance
    local n, S, profits, weights, capacities
    if problem_type == :KS
        n, S, profits, weights, capacities = read_ks_instance(instance_file)
    else
        n, S, profits, weights, capacities = read_mk_instance(instance_file)
    end
    println("n=$n  S=$S")

    # WS profit for gap computation
    ws_avg = nothing
    if ws_binary_file !== nothing && isfile(ws_binary_file)
        ws_vecs = load_binary_vectors(ws_binary_file)
        ws_profits_vec = problem_type == :KS ?
            compute_ws_profits_KS(n, S, profits, weights, capacities, ws_vecs) :
            compute_ws_profits_MK(n, S, profits, weights, capacities, ws_vecs)
        ws_avg = mean(ws_profits_vec)
        @printf("WS avg profit : %.4f\n", ws_avg)
    end

    # Build model
    inst_tag  = splitext(basename(instance_file))[1]
    mkpath(log_dir)
    ts        = Dates.format(now(), "YYYYmmdd_HHMMSS")
    log_file  = joinpath(log_dir, "compact_$(inst_tag)_K$(K)_$(ts).log")

    model = Model(Gurobi.Optimizer)
    #set_optimizer_attribute(model, "NonConvex",  2)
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

    # C2 — knapsack feasibility (big-M when w[k,s]=0)
    if problem_type == :KS
        for s in 1:S
            M_s = sum(weights[s])
            for k in 1:K
                @constraint(model,
                    sum(weights[s][i] * x[i,k] for i in 1:n) <= capacities[s] + M_s * (1 - w[k,s]))
            end
        end
    else
        for s in 1:S
            for d in 1:MK_DIMS
                M_sd = sum(weights[s][d, :])
                for k in 1:K
                    @constraint(model,
                        sum(weights[s][d,i] * x[i,k] for i in 1:n) <= capacities[s][d] + M_sd * (1 - w[k,s]))
                end
            end
        end
    end

    # Bilinear objective
    @objective(model, Max, (1.0/S) *
        sum(profits[s][i] * w[k,s] * x[i,k] for s in 1:S, k in 1:K, i in 1:n))

    println("Variables : $(num_variables(model))")
    println("Solving...")

    t0 = time()
    optimize!(model)
    t_solve = time() - t0
    work_units = get_work_units(model)
    status     = termination_status(model)

    @printf("\nStatus     : %s\n", status)
    @printf("Solve time : %.2f s\n", t_solve)
    @printf("Work units : %.4f\n",   work_units)

    has_values(model) || (println("No solution found."); return nothing)

    obj = objective_value(model)
    @printf("Objective  : %.4f\n", obj)

    _print_cluster_summary(value.(x), value.(w), n, K, S)

    gap_pct = _mip_gap_pct(model, obj)

    _save_results("compact", problem_type, instance_file, n, S, K,
                  obj, ws_avg, gap_pct, t_solve, work_limit, status, work_units)

    return obj, work_units, value.(x), value.(w)
end

# =============================================================================
# FORMULATION 2 — NEW COMPACT (LINEARISED)
# =============================================================================
# Variables : x[i,k] ∈ {0,1}  (item i in cluster k — the policy)
#             q[i,s] ∈ {0,1}  (item i used in scenario s — linearisation)
#             w[k,s] ∈ {0,1}  (scenario s → cluster k)
# Objective : Max (1/S) Σ_{s,i} profits[s][i] · q[i,s]   (linear)
# C1        : Σ_k w[k,s] = 1                              ∀ s
# C2 (KS)   : Σ_i weights[s][i]·q[i,s] ≤ cap[s]          ∀ s
# C2 (MK)   : Σ_i weights[s][d,i]·q[i,s] ≤ cap[s][d]     ∀ s,d
# C3        : x[i,k] − q[i,s] ≥ w[k,s] − 1               ∀ i,k,s
#             x[i,k] − q[i,s] ≤ 1 − w[k,s]               ∀ i,k,s
# =============================================================================

function solve_new_compact_knapsack(
        instance_file::String,
        K::Int,
        problem_type::Symbol;
        work_limit::Float64 = 12000.0,
        ws_binary_file::Union{String,Nothing} = nothing,
        log_dir::String = joinpath(project_root, "Results", "Knapsack", "Compact", "logs")
)
    println("="^70)
    println("NEW COMPACT FORMULATION (linearised) — $(problem_type)")
    println("Instance : $(basename(instance_file))   K=$K   WL=$(work_limit)")
    println("="^70)

    local n, S, profits, weights, capacities
    if problem_type == :KS
        n, S, profits, weights, capacities = read_ks_instance(instance_file)
    else
        n, S, profits, weights, capacities = read_mk_instance(instance_file)
    end
    println("n=$n  S=$S")

    ws_avg = nothing
    if ws_binary_file !== nothing && isfile(ws_binary_file)
        ws_vecs = load_binary_vectors(ws_binary_file)
        ws_profits_vec = problem_type == :KS ?
            compute_ws_profits_KS(n, S, profits, weights, capacities, ws_vecs) :
            compute_ws_profits_MK(n, S, profits, weights, capacities, ws_vecs)
        ws_avg = mean(ws_profits_vec)
        @printf("WS avg profit : %.4f\n", ws_avg)
    end

    inst_tag = splitext(basename(instance_file))[1]
    mkpath(log_dir)
    ts       = Dates.format(now(), "YYYYmmdd_HHMMSS")
    log_file = joinpath(log_dir, "new_compact_$(inst_tag)_K$(K)_$(ts).log")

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

    # C2 — knapsack feasibility on q
    if problem_type == :KS
        for s in 1:S
            @constraint(model, sum(weights[s][i] * q[i,s] for i in 1:n) <= capacities[s])
        end
    else
        for s in 1:S, d in 1:MK_DIMS
            @constraint(model, sum(weights[s][d,i] * q[i,s] for i in 1:n) <= capacities[s][d])
        end
    end

    # C3 — cluster consistency: q[i,s] = x[i,k] for assigned cluster k
    for i in 1:n, k in 1:K, s in 1:S
        @constraint(model, x[i,k] - q[i,s] >= w[k,s] - 1)
        @constraint(model, x[i,k] - q[i,s] <= 1 - w[k,s])
    end

    # Linear objective
    @objective(model, Max, (1.0/S) * sum(profits[s][i] * q[i,s] for s in 1:S, i in 1:n))

    println("Variables : $(num_variables(model))")
    println("Solving...")

    t0 = time()
    optimize!(model)
    t_solve = time() - t0
    work_units = get_work_units(model)
    status     = termination_status(model)

    @printf("\nStatus     : %s\n", status)
    @printf("Solve time : %.2f s\n", t_solve)
    @printf("Work units : %.4f\n",   work_units)

    has_values(model) || (println("No solution found."); return nothing)

    obj = objective_value(model)
    @printf("Objective  : %.4f\n", obj)

    _print_cluster_summary(value.(x), value.(w), n, K, S)

    gap_pct = _mip_gap_pct(model, obj)

    _save_results("new_compact", problem_type, instance_file, n, S, K,
                  obj, ws_avg, gap_pct, t_solve, work_limit, status, work_units)

    return obj, work_units, value.(x), value.(q), value.(w)
end

# =============================================================================
# SHARED HELPERS
# =============================================================================

"""
Return Gurobi's achieved relative MIP gap in %, i.e. |bound − obj| / max(1e-10, |obj|) * 100.
Returns `nothing` if the bound is unavailable / non-finite.
"""
function _mip_gap_pct(model, obj::Float64)
    bound = try
        objective_bound(model)
    catch
        return nothing
    end
    (bound === nothing || !isfinite(bound)) && return nothing
    return abs(bound - obj) / max(1e-10, abs(obj)) * 100
end

function _print_cluster_summary(x_val, w_val, n, K, S)
    println("\nCluster summary:")
    for k in 1:K
        items  = [i for i in 1:n if x_val[i,k] > 0.5]
        scens  = [s for s in 1:S if w_val[k,s] > 0.5]
        println("  Cluster $k : items=$items  |  $(length(scens)) scenarios")
    end
end

function _save_results(formulation::String, problem_type::Symbol,
                        instance_file::String, n::Int, S::Int, K::Int,
                        obj::Float64, ws_avg, gap_pct,
                        t_solve::Float64, work_limit::Float64,
                        status, work_units::Float64)
    inst_tag = splitext(basename(instance_file))[1]
    type_str = string(problem_type)
    out_dir  = joinpath(project_root, "Results", "Knapsack", "Compact", type_str)
    mkpath(out_dir)
    out_file = joinpath(out_dir, "$(formulation)_$(inst_tag)_K$(K).json")

    data = Dict(
        "formulation"   => formulation,
        "problem_type"  => type_str,
        "instance"      => basename(instance_file),
        "n"             => n,
        "S"             => S,
        "K"             => K,
        "objective"     => obj,
        "ws_avg_profit" => ws_avg === nothing ? "null" : ws_avg,
        "gap_pct"       => gap_pct === nothing ? "null" : gap_pct,
        "solve_time_s"  => t_solve,
        "work_limit"    => work_limit,
        "termination"   => string(status),
        "work_units"    => work_units
    )
    save_json_compact(out_file, data)
    println("\nResults saved to: $out_file")
end

# =============================================================================
# CLI
# =============================================================================

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) < 3
        println("Usage: julia Compact_Knapsack.jl <problem_type> <instance_file> <K> [formulation] [work_limit]")
        println("  problem_type : KS | MK")
        println("  instance_file: path to instance txt")
        println("  K            : number of clusters/policies")
        println("  formulation  : 1=Compact bilinear (default)  2=New Compact linearised")
        println("  work_limit   : Gurobi work units (default 12000)")
        println("\nExample:")
        println("  julia Compact/Compact_Knapsack.jl KS Knapsack/instances/KS/KS_n10_S10_1.txt 2")
        println("  julia Compact/Compact_Knapsack.jl MK Knapsack/instances/MK/MK_n10_S10_1.txt 3 2 600")
        exit(1)
    end

    problem_type  = Symbol(ARGS[1])
    instance_file = ARGS[2]
    K             = parse(Int,     ARGS[3])
    formulation   = length(ARGS) >= 4 ? parse(Int,     ARGS[4]) : 1
    work_limit    = length(ARGS) >= 5 ? parse(Float64, ARGS[5]) : 12000.0

    # Infer WS binary vectors file from instance path
    inst_tag  = splitext(basename(instance_file))[1]
    type_str  = string(problem_type)
    ws_file   = joinpath(project_root, "Samples", "Knapsack", "Binary_vectors", type_str, "$(inst_tag).txt")
    ws_arg    = isfile(ws_file) ? ws_file : nothing

    if formulation == 1
        solve_compact_knapsack(instance_file, K, problem_type;
            work_limit=work_limit, ws_binary_file=ws_arg)
    elseif formulation == 2
        solve_new_compact_knapsack(instance_file, K, problem_type;
            work_limit=work_limit, ws_binary_file=ws_arg)
    else
        println("Invalid formulation $formulation. Use 1 or 2.")
        exit(1)
    end
end
