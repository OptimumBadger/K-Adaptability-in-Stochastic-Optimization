# KnapsackRecourseAF.jl
# Recourse variants of KnapsackAF.jl for Knapsack (KS/MK).
# Capacity constraints are soft — violations penalised at PENALTY per unit excess.
# Recourse variable notation:
#   y^s  (KS)  — one per scenario in the pricing subproblem
#   y^s_d (MK) — one per (scenario, dimension)

using JuMP, Gurobi
using MathOptInterface
const MOI = MathOptInterface
using Printf
using Statistics
using Dates

include("ColumnGenerationCore.jl")
include("AssignmentFormulation.jl")

const _project_root_kraf = dirname(@__DIR__)
include(joinpath(_project_root_kraf, "Knapsack", "Heuristic", "Evaluation_Phase.jl"))
include(joinpath(_project_root_kraf, "Knapsack", "RecoursePenalty.jl"))

const PENALTY_R = 2.0

# Resolve recourse penalty α for this problem instance:
#   1. honour an explicit `problem_data["penalty"]` if the caller set one,
#   2. otherwise compute per-instance α via `get_alpha_for_file` using
#      `problem_data["problem_type"]` (:KS|:MK) and `problem_data["instance"]`,
#   3. fall back to the global `PENALTY_R` if neither is available.
function _resolve_penalty_r(problem_data::Dict)
    haskey(problem_data, "penalty") && return problem_data["penalty"]
    if haskey(problem_data, "instance") && haskey(problem_data, "problem_type")
        pt = problem_data["problem_type"]
        return get_alpha_for_file(pt, basename(String(problem_data["instance"])))
    end
    return PENALTY_R
end

# =============================================================================
# SCENARIO ENCODING / DECODING  (identical to KnapsackAF.jl)
# =============================================================================

function encode_scenarios_KS_r(profits, weights, capacities, n::Int, S::Int)
    return [vcat(profits[s], weights[s], [capacities[s]]) for s in 1:S]
end

function decode_scenario_KS_r(sc::Vector{Float64}, n::Int)
    return sc[1:n], sc[n+1:2n], sc[2n+1]
end

function encode_scenarios_MK_r(profits, weights, capacities, n::Int, S::Int)
    return [vcat(profits[s], vec(weights[s]), capacities[s]) for s in 1:S]
end

function decode_scenario_MK_r(sc::Vector{Float64}, n::Int, dims::Int=MK_DIMS)
    pr   = sc[1:n]
    wf   = sc[n+1:n+dims*n]
    caps = sc[n+dims*n+1:n+dims*n+dims]
    return pr, reshape(wf, dims, n), caps
end

# =============================================================================
# COST EVALUATION — recourse: always finite, penalty applied for excess
# =============================================================================

function evaluate_cost_KS_r(solution::Vector{Int}, scenario::Vector{Float64}, problem_data::Dict)
    n = problem_data["n"]
    α = _resolve_penalty_r(problem_data)
    pr, wt, cap = decode_scenario_KS_r(scenario, n)
    load   = sum(wt[i] * solution[i] for i in 1:n)
    excess = max(0.0, load - cap)
    profit = sum(pr[i] * solution[i] for i in 1:n)
    return -(profit - α * excess), 0.0, 0.0
end

function evaluate_cost_MK_r(solution::Vector{Int}, scenario::Vector{Float64}, problem_data::Dict)
    n    = problem_data["n"]
    dims = get(problem_data, "dims", MK_DIMS)
    α    = _resolve_penalty_r(problem_data)
    pr, wt, caps = decode_scenario_MK_r(scenario, n, dims)
    excess = sum(max(0.0, sum(wt[d, i] * solution[i] for i in 1:n) - caps[d]) for d in 1:dims)
    profit = sum(pr[i] * solution[i] for i in 1:n)
    return -(profit - α * excess), 0.0, 0.0
end

# =============================================================================
# BATCH COST EVALUATION
# =============================================================================

function evaluate_cost_batch_KS_r(solutions::Vector{Vector{Int}},
                                    scenarios::Vector{Vector{Float64}},
                                    problem_data::Dict)
    n     = problem_data["n"]
    α     = _resolve_penalty_r(problem_data)
    nscen = length(scenarios)
    nsol  = length(solutions)
    cost_matrix = zeros(nscen, nsol)
    for s in 1:nscen
        pr, wt, cap = decode_scenario_KS_r(scenarios[s], n)
        for j in 1:nsol
            x      = solutions[j]
            load   = sum(wt[i] * x[i] for i in 1:n)
            excess = max(0.0, load - cap)
            profit = sum(pr[i] * x[i] for i in 1:n)
            cost_matrix[s, j] = -(profit - α * excess)
        end
    end
    return cost_matrix, 0.0, 0.0
end

function evaluate_cost_batch_MK_r(solutions::Vector{Vector{Int}},
                                    scenarios::Vector{Vector{Float64}},
                                    problem_data::Dict)
    n     = problem_data["n"]
    dims  = get(problem_data, "dims", MK_DIMS)
    α     = _resolve_penalty_r(problem_data)
    nscen = length(scenarios)
    nsol  = length(solutions)
    cost_matrix = zeros(nscen, nsol)
    for s in 1:nscen
        pr, wt, caps = decode_scenario_MK_r(scenarios[s], n, dims)
        for j in 1:nsol
            x      = solutions[j]
            excess = sum(max(0.0, sum(wt[d, i] * x[i] for i in 1:n) - caps[d]) for d in 1:dims)
            profit = sum(pr[i] * x[i] for i in 1:n)
            cost_matrix[s, j] = -(profit - α * excess)
        end
    end
    return cost_matrix, 0.0, 0.0
end

# =============================================================================
# M VALUES  (placeholder)
# =============================================================================

function calculate_m_values_KS_r(scenarios, dual_lambda, problem_data)
    return zeros(length(scenarios))
end

# =============================================================================
# PRICING SUBPROBLEM — recourse version
#
# Variables:
#   x[i]    ∈ {0,1}   — policy (item i selected)
#   π[s]    ∈ {0,1}   — scenario s covered by this column
#   q[i,s]  ∈ {0,1}   — item i used in scenario s  (= x[i] when π[s]=1, 0 otherwise)
#   y[s]    >= 0       (KS)  y^s  — capacity excess in scenario s
#   y[s,d]  >= 0       (MK)  y^s_d — excess per dimension d
#
# Objective:
#   max  Σ_s λ_s·π[s]  +  Σ_{s,i} p[s][i]·q[i,s]  −  PENALTY · Σ_s y[s]       (KS)
#   max  Σ_s λ_s·π[s]  +  Σ_{s,i} p[s][i]·q[i,s]  −  PENALTY · Σ_{s,d} y[s,d] (MK)
#
# Constraints:
#   C_excess (KS) : y[s] >= Σ_i wt[s][i]·q[i,s] − cap[s]          ∀ s
#   C_excess (MK) : y[s,d] >= Σ_i wt[s][d,i]·q[i,s] − cap[s][d]  ∀ s,d
#   C2            : q[i,s] <= π[s]                                   ∀ i,s
#   C3            : x[i] − q[i,s] ∈ [−(1−π[s]), (1−π[s])]          ∀ i,s
# =============================================================================

function af_pricing_type2_KS_r(scenarios, dual_lambda, dual_mu, problem_data;
                                 use_solution_pool::Bool=true,
                                 return_nodes::Bool=false,
                                 work_limit::Float64=Inf,
                                 opt_worklimit::Float64=DEFAULT_OPT_WORKLIMIT,
                                 analysis::Dict{Symbol,Any}=Dict{Symbol,Any}(),
                                 log_file=nothing,
                                 iteration=nothing,
                                 rc_tol::Float64=0.0)
    n     = problem_data["n"]
    S     = length(scenarios)
    is_mk = get(problem_data, "problem_type", :KS) == :MK
    dims  = get(problem_data, "dims", MK_DIMS)
    α     = _resolve_penalty_r(problem_data)

    if is_mk
        scen_pr   = Vector{Vector{Float64}}(undef, S)
        scen_wt   = Vector{Matrix{Float64}}(undef, S)
        scen_caps = Vector{Vector{Float64}}(undef, S)
        for s in 1:S
            scen_pr[s], scen_wt[s], scen_caps[s] = decode_scenario_MK_r(scenarios[s], n, dims)
        end
    else
        scen_pr   = Vector{Vector{Float64}}(undef, S)
        scen_wt   = Vector{Vector{Float64}}(undef, S)
        scen_caps = Vector{Float64}(undef, S)
        for s in 1:S
            scen_pr[s], scen_wt[s], scen_caps[s] = decode_scenario_KS_r(scenarios[s], n)
        end
    end

    model = Model(Gurobi.Optimizer)
    set_optimizer_attribute(model, "OutputFlag", 1)
    set_optimizer_attribute(model, "LogToConsole", 1)
    if use_solution_pool
        set_optimizer_attribute(model, "PoolSearchMode", 2)
        set_optimizer_attribute(model, "PoolSolutions", 10)
    end

    if log_file !== nothing && iteration !== nothing
        open(log_file, "a") do file
            println(file, "\n" * "="^80)
            println(file, "PRICING SUBPROBLEM RECOURSE ($(is_mk ? "MK" : "KS")) - ITERATION $iteration")
            println(file, "="^80)
            println(file, "Timestamp: $(now())")
            println(file, "n=$n  S=$S  penalty=$α")
            println(file, "="^80)
        end
        set_optimizer_attribute(model, "LogFile", log_file)
    end

    @variable(model, x[1:n], Bin)
    @variable(model, pi_var[1:S], Bin)
    # Per-scenario copy: continuous in [0,1]. Integrality is implied — the
    # linking rows force q = x when pi[s]=1 and q = 0 when pi[s]=0, so with
    # x and pi binary there is nothing left to branch on (paper eq. 0 <= q^s <= 1*pi_s).
    @variable(model, q[1:n, 1:S] >= 0)

    if is_mk
        @variable(model, y[1:S, 1:dims] >= 0)

        # C_excess: y[s,d] >= excess over the pi[s]-scaled capacity
        # (paper eq. (17c): T^s q^s + W^s y^s >= h^s pi_s). The pi[s] factor is
        # redundant at integrality — C2 forces q=0 when pi[s]=0 — but it tightens
        # the LP relaxation. Matches KnapsackRecourseSF.jl:384/394.
        for s in 1:S, d in 1:dims
            @constraint(model,
                y[s, d] >= sum(scen_wt[s][d, i] * q[i, s] for i in 1:n) - scen_caps[s][d] * pi_var[s])
        end

        @objective(model, Max,
            sum(dual_lambda[s] * pi_var[s] for s in 1:S) +
            sum(scen_pr[s][i] * q[i, s] for s in 1:S, i in 1:n) -
            α * sum(y[s, d] for s in 1:S, d in 1:dims))
    else
        @variable(model, y[1:S] >= 0)

        # C_excess: y[s] >= excess over the pi[s]-scaled capacity  (see MK branch)
        for s in 1:S
            @constraint(model,
                y[s] >= sum(scen_wt[s][i] * q[i, s] for i in 1:n) - scen_caps[s] * pi_var[s])
        end

        @objective(model, Max,
            sum(dual_lambda[s] * pi_var[s] for s in 1:S) +
            sum(scen_pr[s][i] * q[i, s] for s in 1:S, i in 1:n) -
            α * sum(y[s] for s in 1:S))
    end

    # C2: q ≤ π[s]
    for s in 1:S, i in 1:n
        @constraint(model, q[i, s] <= pi_var[s])
    end

    # C3: cluster consistency
    for s in 1:S, i in 1:n
        @constraint(model, x[i] - q[i, s] >= -(1 - pi_var[s]))
        @constraint(model, x[i] - q[i, s] <=  (1 - pi_var[s]))
    end

    pricing_work_units = 0.0
    pricing_runtime    = 0.0
    last_work = 0.0
    analysis[:phase1_optimal] = false
    analysis[:went_phase2]    = false
    analysis[:pricing_proven_optimal] = false
    analysis[:pricing_ub] = Inf

    # Time-mode limits (stashed by CG core in problem_data; -1 / Inf = disabled).
    cg_time_limit     = get(problem_data, "cg_time_limit",     Inf)
    cg_opt_time_limit = get(problem_data, "cg_opt_time_limit", -1.0)
    time_mode         = cg_opt_time_limit > 0.0 || isfinite(cg_time_limit)
    pricing_wall_t0   = time()

    # Phase 1: quick solve, gated by opt_worklimit (WU) or cg_opt_time_limit (time).
    phase1_active = time_mode ? (cg_opt_time_limit > 0.0) : (isfinite(opt_worklimit) && opt_worklimit > 0.0)
    if phase1_active
        if time_mode
            set_optimizer_attribute(model, "TimeLimit", cg_opt_time_limit)
        else
            set_optimizer_attribute(model, "WorkLimit", opt_worklimit)
        end
        optimize!(model)

        try
            w = MOI.get(backend(model), Gurobi.ModelAttribute("Work"))
            pricing_work_units += max(0.0, w - last_work)
            last_work = w
        catch end
        pricing_runtime += solve_time(model)

        ts = termination_status(model)
        analysis[:phase1_optimal] = ts == MOI.OPTIMAL
        try
            analysis[:pricing_ub] = MOI.get(backend(model), Gurobi.ModelAttribute("ObjBound"))
        catch end

        if ts == MOI.OPTIMAL
            opt_obj = objective_value(model)
            analysis[:runtime] = pricing_runtime
            analysis[:pricing_proven_optimal] = true
            if opt_obj + dual_mu > rc_tol
                return return_pricing_payload([value.(x)], [opt_obj],
                    pricing_work_units, return_nodes, model; analysis=analysis)
            else
                return return_pricing_payload(Vector{Vector{Float64}}(), Float64[],
                    pricing_work_units, return_nodes, model; analysis=analysis)
            end
        else
            kept, kept_objs = collect_pool_rc_cap10(model, x, dual_mu, use_solution_pool; rc_tol=rc_tol)
            if !isempty(kept)
                analysis[:runtime] = pricing_runtime
                return return_pricing_payload(kept, kept_objs,
                    pricing_work_units, return_nodes, model; analysis=analysis)
            end
        end
    end

    # Phase 2: push to optimality with remaining budget.
    # In time mode, Gurobi TimeLimit is cumulative from model creation, so we pass
    # the full remaining CG time budget. In WU mode, WorkLimit is cumulative on the
    # model, so we pass work_limit as-is (not the delta).
    phase2_active = time_mode ? (isfinite(cg_time_limit) && cg_time_limit > (time() - pricing_wall_t0)) :
                                (isfinite(work_limit)    && work_limit    > pricing_work_units)
    if phase2_active
        analysis[:went_phase2] = true
        if time_mode
            remaining_phase2_time = max(1.0, cg_time_limit - (time() - pricing_wall_t0))
            set_optimizer_attribute(model, "TimeLimit", remaining_phase2_time)
        else
            set_optimizer_attribute(model, "WorkLimit", work_limit)
        end
        optimize!(model)

        try
            w2 = MOI.get(backend(model), Gurobi.ModelAttribute("Work"))
            pricing_work_units += max(0.0, w2 - last_work)
        catch end
        pricing_runtime += solve_time(model)

        analysis[:pricing_proven_optimal] = termination_status(model) == MOI.OPTIMAL
        try
            analysis[:pricing_ub] = MOI.get(backend(model), Gurobi.ModelAttribute("ObjBound"))
        catch end
        kept, kept_objs = collect_pool_rc_cap10(model, x, dual_mu, use_solution_pool; rc_tol=rc_tol)
        analysis[:runtime] = pricing_runtime
        return return_pricing_payload(kept, kept_objs,
            pricing_work_units, return_nodes, model; analysis=analysis)
    end

    analysis[:runtime] = pricing_runtime
    return return_pricing_payload(Vector{Vector{Float64}}(), Float64[],
        pricing_work_units, return_nodes, model; analysis=analysis)
end

# =============================================================================
# DISPATCHER
# =============================================================================

function build_pricing_model_AF_KS_r(scenarios, dual_lambda, dual_mu, problem_data,
                                       pricing_type, work_limit, opt_worklimit,
                                       use_solution_pool, return_nodes, log_file, iteration)
    if get(problem_data, "use_bb_pricing", false)
        analysis = Dict{Symbol, Any}()
        if !haskey(problem_data, "bb_cache")
            problem_data["bb_cache"] = BBCache()
            println("  [BB pricing] Initializing BB cache (first CG iteration)")
        else
            println("  [BB pricing] Reusing BB cache ($(length(problem_data["bb_cache"])) nodes cached)")
        end
        bb_fn = get(problem_data, "problem_type", :KS) == :MK ? branch_and_bound_MK_r : branch_and_bound_KS_r
        # Forward CG's time budget so BB uses wall-clock termination in time mode.
        bb_time_limit = get(problem_data, "cg_time_limit", Inf)
        x_star, L_hat, UB_final, gap_final, problem_data["bb_cache"], bb_work, bb_nodes, bb_hit_rate, bb_runtime, bb_bstats =
            bb_fn(problem_data, scenarios, dual_lambda;
                work_limit         = work_limit,
                time_limit         = bb_time_limit,
                cache              = problem_data["bb_cache"],
                log_file           = _bb_log_file(problem_data, iteration),
                branching_strategy = get(problem_data, "bb_branching_strategy", "F"),
                verbose            = _bb_log_on())
        analysis[:bb_lb]              = L_hat
        analysis[:bb_ub]              = UB_final
        analysis[:bb_gap]             = gap_final
        analysis[:bb_nodes_processed] = bb_nodes
        analysis[:bb_cache_hit_rate]  = bb_hit_rate
        analysis[:bb_cache_size]      = length(problem_data["bb_cache"])
        # Branching diagnostics — see KnapsackAF.jl for why raw counters are kept.
        analysis[:bb_branch_decisions] = bb_bstats.branch_decisions
        analysis[:bb_tied_decisions]   = bb_bstats.tied_decisions
        analysis[:bb_active_sum]       = bb_bstats.active_sum
        analysis[:bb_min_active]       = bb_bstats.min_active
        analysis[:bb_tie_pct]          = bb_bstats.tie_pct
        analysis[:bb_mean_active]      = bb_bstats.mean_active
        analysis[:runtime]            = bb_runtime
        # BB proved optimality iff gap collapsed. If work-limit hit, gap_final > 0
        # and an "empty" pricing return must be treated as WORK_LIMIT, not OPTIMAL.
        analysis[:pricing_proven_optimal] = gap_final < 1e-6
        solutions  = [float.(x_star)]
        objectives = [L_hat]
        if return_nodes
            return solutions, objectives, bb_work, bb_nodes, analysis
        else
            return solutions, objectives, bb_work, analysis
        end
    end

    analysis = Dict{Symbol, Any}()
    rc_tol   = get(problem_data, "convergence_tol", 0.0)
    return af_pricing_type2_KS_r(scenarios, dual_lambda, dual_mu, problem_data;
        use_solution_pool = use_solution_pool,
        return_nodes      = return_nodes,
        work_limit        = work_limit,
        opt_worklimit     = opt_worklimit,
        analysis          = analysis,
        log_file          = log_file,
        iteration         = iteration,
        rc_tol            = rc_tol)
end
