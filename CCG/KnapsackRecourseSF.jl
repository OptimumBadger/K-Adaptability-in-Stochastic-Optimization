# KnapsackRecourseSF.jl
# Recourse variants of KnapsackSF.jl for Knapsack (KS/MK) — Subset Formulation.
# Capacity constraints are soft: violations penalised at α per unit excess.
#
# Per-instance α resolved via `_resolve_penalty_r(problem_data)` (defined in
# KnapsackRecourseAF.jl): honours `problem_data["penalty"]` if set, otherwise
# computes α from `basename(problem_data["instance"])` via `get_alpha_for_file`,
# falling back to `PENALTY_R` if neither is available.
#
# Requires (included by the entry-point before this file):
#   KnapsackRecourseAF.jl → decode_scenario_KS_r, decode_scenario_MK_r, MK_DIMS,
#                            DEFAULT_OPT_WORKLIMIT, PENALTY_R, _resolve_penalty_r,
#                            collect_pool_rc_cap10, return_pricing_payload
#   SubsetFormulation.jl  → solve_sf_master_problem, build_cost_vector
#
# f(A) = min_{x} { -Σ_{s∈A} (profit_s(x) - α * excess_s(x)) }
# Pricing: min -Σ_{s,i} p_s[i] q[i,s] + α Σ_s v[s]
#                  - Σ_s λ_s π[s] - μ

# =============================================================================
# SUBSET COST EVALUATION  f(A) — KS (soft capacity)
# =============================================================================

function evaluate_subset_cost_KS_r(
    subset_vector::Vector{Int},
    scenarios::Vector{Vector{Float64}},
    problem_data::Dict
)
    n = problem_data["n"]
    S = length(scenarios)
    α = _resolve_penalty_r(problem_data)

    if sum(subset_vector) < 1e-7
        return 0.0, 0.0, 0.0
    end

    active = [s for s in 1:S if subset_vector[s] == 1]

    scen_pr  = [decode_scenario_KS_r(scenarios[s], n)[1] for s in active]
    scen_wt  = [decode_scenario_KS_r(scenarios[s], n)[2] for s in active]
    scen_cap = [decode_scenario_KS_r(scenarios[s], n)[3] for s in active]

    model = Model(Gurobi.Optimizer)
    set_optimizer_attribute(model, "OutputFlag", 0)

    @variable(model, x[1:n], Bin)
    @variable(model, v[1:length(active)] >= 0)

    for k in 1:length(active)
        @constraint(model, v[k] >= sum(scen_wt[k][i]*x[i] for i in 1:n) - scen_cap[k])
    end

    obj_pr  = [-sum(scen_pr[k][i] for k in 1:length(active)) for i in 1:n]
    @objective(model, Min,
        sum(obj_pr[i]*x[i] for i in 1:n) + α * sum(v[k] for k in 1:length(active)))

    optimize!(model)

    wu = 0.0
    try; wu = MOI.get(backend(model), Gurobi.ModelAttribute("Work")); catch; end
    rt = solve_time(model)

    return termination_status(model) == MOI.OPTIMAL ? (objective_value(model), wu, rt) : (Inf, wu, rt)
end

# =============================================================================
# SUBSET COST EVALUATION  f(A) — MK (soft capacity)
# =============================================================================

function evaluate_subset_cost_MK_r(
    subset_vector::Vector{Int},
    scenarios::Vector{Vector{Float64}},
    problem_data::Dict
)
    n    = problem_data["n"]
    dims = get(problem_data, "dims", MK_DIMS)
    S    = length(scenarios)
    α    = _resolve_penalty_r(problem_data)

    if sum(subset_vector) < 1e-7
        return 0.0, 0.0, 0.0
    end

    active = [s for s in 1:S if subset_vector[s] == 1]
    na     = length(active)

    scen_pr   = [decode_scenario_MK_r(scenarios[s], n, dims)[1] for s in active]
    scen_wt   = [decode_scenario_MK_r(scenarios[s], n, dims)[2] for s in active]
    scen_caps = [decode_scenario_MK_r(scenarios[s], n, dims)[3] for s in active]

    model = Model(Gurobi.Optimizer)
    set_optimizer_attribute(model, "OutputFlag", 0)

    @variable(model, x[1:n], Bin)
    @variable(model, v[1:na, 1:dims] >= 0)

    for k in 1:na, d in 1:dims
        @constraint(model, v[k, d] >= sum(scen_wt[k][d, i]*x[i] for i in 1:n) - scen_caps[k][d])
    end

    obj_pr = [-sum(scen_pr[k][i] for k in 1:na) for i in 1:n]
    @objective(model, Min,
        sum(obj_pr[i]*x[i] for i in 1:n) + α * sum(v[k, d] for k in 1:na, d in 1:dims))

    optimize!(model)

    wu = 0.0
    try; wu = MOI.get(backend(model), Gurobi.ModelAttribute("Work")); catch; end
    rt = solve_time(model)

    return termination_status(model) == MOI.OPTIMAL ? (objective_value(model), wu, rt) : (Inf, wu, rt)
end

# =============================================================================
# SF PRICING TYPE 1 RECOURSE — literal image 1+2 formulation
#
# Variables: x[i] ∈ {0,1}, π[s] ∈ {0,1}, y[s] ≥ 0 (excess), q[i,s] = x[i]·π[s],
#            u[s] = y[s]·π[s]
#
# min  -Σ_{s,i} p_s[i] q[i,s]  +  P Σ_s u[s]  -  Σ_s λ_s π[s]  -  μ
# s.t. Σ_i w_s[i] x[i] − y[s] ≤ cap_s + M_s(1−π[s])           ∀s     (11b big-M)
#      q[i,s] ≤ x[i],  q[i,s] ≤ π[s],  q[i,s] ≥ x[i]+π[s]−1            (McCormick)
#      u[s] ≤ y[s],  u[s] ≤ M_s·π[s],  u[s] ≥ y[s] + M_s(π[s]−1)       (image 2)
#
# Big-M  M_s = Σ_i w_s[i]  (per dim for MK).
# =============================================================================

function sf_pricing_type1_KS_r(
    scenarios, dual_lambda, dual_mu, problem_data;
    use_solution_pool::Bool=true,
    return_nodes::Bool=false,
    work_limit::Float64=Inf,
    opt_worklimit::Float64=DEFAULT_OPT_WORKLIMIT,
    analysis::Dict{Symbol,Any}=Dict{Symbol,Any}(),
    log_file=nothing,
    iteration=nothing
)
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
            pr, wt, caps = decode_scenario_MK_r(scenarios[s], n, dims)
            scen_pr[s] = pr; scen_wt[s] = wt; scen_caps[s] = caps
        end
    else
        scen_pr  = Vector{Vector{Float64}}(undef, S)
        scen_wt  = Vector{Vector{Float64}}(undef, S)
        scen_cap = Vector{Float64}(undef, S)
        for s in 1:S
            pr, wt, cap = decode_scenario_KS_r(scenarios[s], n)
            scen_pr[s] = pr; scen_wt[s] = wt; scen_cap[s] = cap
        end
    end

    model = Model(Gurobi.Optimizer)
    set_optimizer_attribute(model, "OutputFlag", 1)
    if use_solution_pool
        set_optimizer_attribute(model, "PoolSearchMode", 2)
        set_optimizer_attribute(model, "PoolSolutions", 10)
    end

    if log_file !== nothing && iteration !== nothing
        open(log_file, "a") do file
            println(file, "\n" * "="^80)
            println(file, "PRICING TYPE 1 SF RECOURSE ($(is_mk ? "MK" : "KS")) — ITERATION $iteration")
            println(file, "="^80)
            println(file, "Timestamp: $(now())")
            println(file, "n=$n  S=$S  penalty=$α")
            println(file, "="^80)
        end
        set_optimizer_attribute(model, "LogFile", log_file)
        set_optimizer_attribute(model, "LogToConsole", 0)
    end

    @variable(model, x[1:n], Bin)
    @variable(model, pi_var[1:S], Bin)
    @variable(model, q[1:n, 1:S], Bin)

    # McCormick: q[i,s] = x[i] * pi_var[s]
    for s in 1:S, i in 1:n
        @constraint(model, q[i, s] <= x[i])
        @constraint(model, q[i, s] <= pi_var[s])
        @constraint(model, q[i, s] >= x[i] + pi_var[s] - 1)
    end

    if is_mk
        # Big-M per (scenario, dim) = sum of weights for that (s, d)
        M_sd = [sum(scen_wt[s][d, :]) for s in 1:S, d in 1:dims]

        @variable(model, y[1:S, 1:dims] >= 0)   # excess
        @variable(model, u[1:S, 1:dims] >= 0)   # u[s,d] = y[s,d] * pi[s]

        # (11b) big-M: w^T x - y <= cap + M(1 - pi)
        for s in 1:S, d in 1:dims
            @constraint(model,
                sum(scen_wt[s][d, i]*x[i] for i in 1:n) - y[s, d] <=
                scen_caps[s][d] + M_sd[s, d]*(1 - pi_var[s]))
        end

        # Image 2: u = y * pi linearization with N = M_sd
        for s in 1:S, d in 1:dims
            @constraint(model, u[s, d] <= y[s, d])
            @constraint(model, u[s, d] <= M_sd[s, d]*pi_var[s])
            @constraint(model, u[s, d] >= y[s, d] + M_sd[s, d]*(pi_var[s] - 1))
        end

        @objective(model, Min,
            -sum(scen_pr[s][i]*q[i, s] for s in 1:S, i in 1:n) +
            α * sum(u[s, d] for s in 1:S, d in 1:dims) -
            sum(dual_lambda[s]*pi_var[s] for s in 1:S) - dual_mu)
    else
        # Big-M per scenario = sum of weights for that scenario
        M_s = [sum(scen_wt[s]) for s in 1:S]

        @variable(model, y[1:S] >= 0)   # excess
        @variable(model, u[1:S] >= 0)   # u[s] = y[s] * pi[s]

        # (11b) big-M: w^T x - y <= cap + M(1 - pi)
        for s in 1:S
            @constraint(model,
                sum(scen_wt[s][i]*x[i] for i in 1:n) - y[s] <=
                scen_cap[s] + M_s[s]*(1 - pi_var[s]))
        end

        # Image 2: u = y * pi linearization with N = M_s
        for s in 1:S
            @constraint(model, u[s] <= y[s])
            @constraint(model, u[s] <= M_s[s]*pi_var[s])
            @constraint(model, u[s] >= y[s] + M_s[s]*(pi_var[s] - 1))
        end

        @objective(model, Min,
            -sum(scen_pr[s][i]*q[i, s] for s in 1:S, i in 1:n) +
            α * sum(u[s] for s in 1:S) -
            sum(dual_lambda[s]*pi_var[s] for s in 1:S) - dual_mu)
    end

    pricing_wu = 0.0
    pricing_rt = 0.0
    last_work  = 0.0
    analysis[:phase1_optimal] = false
    analysis[:went_phase2]    = false
    analysis[:pricing_proven_optimal] = false

    # Phase 1: quick solve
    if isfinite(opt_worklimit) && opt_worklimit > 0.0
        set_optimizer_attribute(model, "MIPFocus", 1)
        set_optimizer_attribute(model, "WorkLimit", opt_worklimit)
        optimize!(model)

        try
            w = MOI.get(backend(model), Gurobi.ModelAttribute("Work"))
            pricing_wu += max(0.0, w - last_work); last_work = w
        catch end
        pricing_rt += solve_time(model)

        analysis[:phase1_optimal] = termination_status(model) == MOI.OPTIMAL

        max_sols_p1 = analysis[:phase1_optimal] ? 1 : 10
        kept, kept_objs = collect_pool_rc_cap10(model, pi_var, dual_mu, use_solution_pool, "SF"; max_solutions=max_sols_p1)
        if !isempty(kept)
            analysis[:went_phase2] = false
            analysis[:runtime]     = pricing_rt
            analysis[:pricing_proven_optimal] = analysis[:phase1_optimal]
            return return_pricing_payload(kept, kept_objs, pricing_wu, return_nodes, model; analysis=analysis)
        end
        if analysis[:phase1_optimal]
            analysis[:runtime] = pricing_rt
            analysis[:pricing_proven_optimal] = true
            return return_pricing_payload(Vector{Vector{Float64}}(), Float64[], pricing_wu, return_nodes, model; analysis=analysis)
        end
    end

    # Phase 2: push to optimality
    # Gurobi's Work is cumulative on the model, so WorkLimit must be the
    # cumulative target (work_limit), not the delta (work_limit - pricing_wu).
    if isfinite(work_limit) && work_limit > pricing_wu
        analysis[:went_phase2] = true
        set_optimizer_attribute(model, "MIPFocus", 0)
        set_optimizer_attribute(model, "WorkLimit", work_limit)
        optimize!(model)

        try
            w2 = MOI.get(backend(model), Gurobi.ModelAttribute("Work"))
            pricing_wu += max(0.0, w2 - last_work)
        catch end
        pricing_rt += solve_time(model)

        analysis[:pricing_proven_optimal] = termination_status(model) == MOI.OPTIMAL
        kept, kept_objs = collect_pool_rc_cap10(model, pi_var, dual_mu, use_solution_pool, "SF")
        analysis[:runtime] = pricing_rt
        return return_pricing_payload(kept, kept_objs, pricing_wu, return_nodes, model; analysis=analysis)
    end

    analysis[:runtime] = pricing_rt
    return return_pricing_payload(Vector{Vector{Float64}}(), Float64[], pricing_wu, return_nodes, model; analysis=analysis)
end

# =============================================================================
# SF PRICING TYPE 2 RECOURSE — x_s[i,s] copy variables, v[s] excess
#
# min  -Σ_{s,i} p_s[i] x_s[i,s]  +  P Σ_s v[s]  -  Σ_s λ_s π[s]  -  μ
# s.t. v[s] ≥ Σ_i w_s[i] x_s[i,s] − cap_s   ∀s  (v[s]=0 when π[s]=0, x_s=0)
#      x_s[i,s] ≤ π[s]
#      x[i] − x_s[i,s] ∈ [−(1−π[s]),  1−π[s]]
# =============================================================================

function sf_pricing_type2_KS_r(
    scenarios, dual_lambda, dual_mu, problem_data;
    use_solution_pool::Bool=true,
    return_nodes::Bool=false,
    work_limit::Float64=Inf,
    opt_worklimit::Float64=DEFAULT_OPT_WORKLIMIT,
    analysis::Dict{Symbol,Any}=Dict{Symbol,Any}(),
    log_file=nothing,
    iteration=nothing
)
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
            pr, wt, caps = decode_scenario_MK_r(scenarios[s], n, dims)
            scen_pr[s] = pr; scen_wt[s] = wt; scen_caps[s] = caps
        end
    else
        scen_pr  = Vector{Vector{Float64}}(undef, S)
        scen_wt  = Vector{Vector{Float64}}(undef, S)
        scen_cap = Vector{Float64}(undef, S)
        for s in 1:S
            pr, wt, cap = decode_scenario_KS_r(scenarios[s], n)
            scen_pr[s] = pr; scen_wt[s] = wt; scen_cap[s] = cap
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
            println(file, "PRICING TYPE 2 SF RECOURSE ($(is_mk ? "MK" : "KS")) — ITERATION $iteration")
            println(file, "="^80)
            println(file, "Timestamp: $(now())")
            println(file, "n=$n  S=$S  penalty=$α")
            println(file, "="^80)
        end
        set_optimizer_attribute(model, "LogFile", log_file)
        set_optimizer_attribute(model, "LogToConsole", 1)
    end

    @variable(model, x[1:n], Bin)
    @variable(model, pi_var[1:S], Bin)
    # Per-scenario copy: continuous in [0,1]. Integrality is implied — the
    # linking rows force x_s = x when pi[s]=1 and x_s = 0 when pi[s]=0, so with
    # x and pi binary there is nothing left to branch on (paper eq. 0 <= q^s <= 1*pi_s).
    @variable(model, x_s[1:n, 1:S] >= 0)

    for s in 1:S, i in 1:n
        @constraint(model, x_s[i, s] <= pi_var[s])
        @constraint(model, x[i] - x_s[i, s] <=  (1 - pi_var[s]))
        @constraint(model, x[i] - x_s[i, s] >= -(1 - pi_var[s]))
    end

    if is_mk
        @variable(model, y[1:S, 1:dims] >= 0)
        for s in 1:S, d in 1:dims
            @constraint(model,
                y[s, d] >= sum(scen_wt[s][d, i]*x_s[i, s] for i in 1:n) - scen_caps[s][d]*pi_var[s])
        end
        @objective(model, Min,
            -sum(scen_pr[s][i]*x_s[i, s] for s in 1:S, i in 1:n) +
            α * sum(y[s, d] for s in 1:S, d in 1:dims) -
            sum(dual_lambda[s]*pi_var[s] for s in 1:S) - dual_mu)
    else
        @variable(model, y[1:S] >= 0)
        for s in 1:S
            @constraint(model,
                y[s] >= sum(scen_wt[s][i]*x_s[i, s] for i in 1:n) - scen_cap[s]*pi_var[s])
        end
        @objective(model, Min,
            -sum(scen_pr[s][i]*x_s[i, s] for s in 1:S, i in 1:n) +
            α * sum(y[s] for s in 1:S) -
            sum(dual_lambda[s]*pi_var[s] for s in 1:S) - dual_mu)
    end

    pricing_wu = 0.0
    pricing_rt = 0.0
    last_work  = 0.0
    analysis[:phase1_optimal] = false
    analysis[:went_phase2]    = false
    analysis[:pricing_proven_optimal] = false

    # Phase 1: quick solve
    if isfinite(opt_worklimit) && opt_worklimit > 0.0
        set_optimizer_attribute(model, "MIPFocus", 1)
        set_optimizer_attribute(model, "WorkLimit", opt_worklimit)
        optimize!(model)

        try
            w = MOI.get(backend(model), Gurobi.ModelAttribute("Work"))
            pricing_wu += max(0.0, w - last_work); last_work = w
        catch end
        pricing_rt += solve_time(model)

        analysis[:phase1_optimal] = termination_status(model) == MOI.OPTIMAL

        max_sols_p1 = analysis[:phase1_optimal] ? 1 : 10
        kept, kept_objs = collect_pool_rc_cap10(model, pi_var, dual_mu, use_solution_pool, "SF"; max_solutions=max_sols_p1)
        if !isempty(kept)
            analysis[:went_phase2] = false
            analysis[:runtime]     = pricing_rt
            analysis[:pricing_proven_optimal] = analysis[:phase1_optimal]
            return return_pricing_payload(kept, kept_objs, pricing_wu, return_nodes, model; analysis=analysis)
        end
        if analysis[:phase1_optimal]
            analysis[:runtime] = pricing_rt
            analysis[:pricing_proven_optimal] = true
            return return_pricing_payload(Vector{Vector{Float64}}(), Float64[], pricing_wu, return_nodes, model; analysis=analysis)
        end
    end

    # Phase 2: push to optimality
    # Gurobi's Work is cumulative on the model, so WorkLimit must be the
    # cumulative target (work_limit), not the delta (work_limit - pricing_wu).
    if isfinite(work_limit) && work_limit > pricing_wu
        analysis[:went_phase2] = true
        set_optimizer_attribute(model, "MIPFocus", 0)
        set_optimizer_attribute(model, "WorkLimit", work_limit)
        optimize!(model)

        try
            w2 = MOI.get(backend(model), Gurobi.ModelAttribute("Work"))
            pricing_wu += max(0.0, w2 - last_work)
        catch end
        pricing_rt += solve_time(model)

        analysis[:pricing_proven_optimal] = termination_status(model) == MOI.OPTIMAL
        kept, kept_objs = collect_pool_rc_cap10(model, pi_var, dual_mu, use_solution_pool, "SF")
        analysis[:runtime] = pricing_rt
        return return_pricing_payload(kept, kept_objs, pricing_wu, return_nodes, model; analysis=analysis)
    end

    analysis[:runtime] = pricing_rt
    return return_pricing_payload(Vector{Vector{Float64}}(), Float64[], pricing_wu, return_nodes, model; analysis=analysis)
end

# =============================================================================
# DISPATCHER
# =============================================================================

function build_pricing_model_SF_KS_r(
    scenarios, dual_lambda, dual_mu, problem_data,
    pricing_type, work_limit, opt_worklimit,
    use_solution_pool, return_nodes, log_file, iteration
)
    if pricing_type == 1
        analysis = Dict{Symbol, Any}()
        return sf_pricing_type1_KS_r(scenarios, dual_lambda, dual_mu, problem_data;
            use_solution_pool=use_solution_pool, return_nodes=return_nodes,
            work_limit=work_limit, opt_worklimit=opt_worklimit,
            analysis=analysis, log_file=log_file, iteration=iteration)
    elseif pricing_type == 2
        analysis = Dict{Symbol, Any}()
        return sf_pricing_type2_KS_r(scenarios, dual_lambda, dual_mu, problem_data;
            use_solution_pool=use_solution_pool, return_nodes=return_nodes,
            work_limit=work_limit, opt_worklimit=opt_worklimit,
            analysis=analysis, log_file=log_file, iteration=iteration)
    else
        error("Invalid pricing_type. Use 1 or 2.")
    end
end
