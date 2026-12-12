# KnapsackSF.jl
# Problem-specific implementations for Knapsack (KS/MK) — Subset Formulation (SF)
#
# Requires (included by the entry-point before this file):
#   KnapsackAF.jl       → decode_scenario_KS, decode_scenario_MK, MK_DIMS,
#                          DEFAULT_OPT_WORKLIMIT, collect_pool_rc_cap10,
#                          return_pricing_payload
#   SubsetFormulation.jl → solve_sf_master_problem, build_cost_vector
#
# f(A) = min_{x binary} { -Σ_{s∈A} profit_s(x) : cap_s satisfied ∀s∈A }
# Pricing: min -Σ_{s,i} p_s[i] q[i,s] - Σ_s λ_s π[s] - μ

# =============================================================================
# SUBSET COST EVALUATION  f(A) — KS
# =============================================================================

function evaluate_subset_cost_KS(
    subset_vector::Vector{Int},
    scenarios::Vector{Vector{Float64}},
    problem_data::Dict
)
    n = problem_data["n"]
    S = length(scenarios)

    if sum(subset_vector) < 1e-7
        return 0.0, 0.0, 0.0
    end

    active = [s for s in 1:S if subset_vector[s] == 1]

    scen_pr  = [decode_scenario_KS(scenarios[s], n)[1] for s in active]
    scen_wt  = [decode_scenario_KS(scenarios[s], n)[2] for s in active]
    scen_cap = [decode_scenario_KS(scenarios[s], n)[3] for s in active]

    model = Model(Gurobi.Optimizer)
    set_optimizer_attribute(model, "OutputFlag", 0)

    @variable(model, x[1:n], Bin)

    for k in 1:length(active)
        @constraint(model, sum(scen_wt[k][i]*x[i] for i in 1:n) <= scen_cap[k])
    end

    obj_coeffs = [-sum(scen_pr[k][i] for k in 1:length(active)) for i in 1:n]
    @objective(model, Min, sum(obj_coeffs[i]*x[i] for i in 1:n))

    optimize!(model)

    wu = 0.0
    try; wu = MOI.get(backend(model), Gurobi.ModelAttribute("Work")); catch; end
    rt = solve_time(model)

    return termination_status(model) == MOI.OPTIMAL ? (objective_value(model), wu, rt) : (Inf, wu, rt)
end

# =============================================================================
# SUBSET COST EVALUATION  f(A) — MK
# =============================================================================

function evaluate_subset_cost_MK(
    subset_vector::Vector{Int},
    scenarios::Vector{Vector{Float64}},
    problem_data::Dict
)
    n    = problem_data["n"]
    dims = get(problem_data, "dims", MK_DIMS)
    S    = length(scenarios)

    if sum(subset_vector) < 1e-7
        return 0.0, 0.0, 0.0
    end

    active = [s for s in 1:S if subset_vector[s] == 1]

    scen_pr   = [decode_scenario_MK(scenarios[s], n, dims)[1] for s in active]
    scen_wt   = [decode_scenario_MK(scenarios[s], n, dims)[2] for s in active]
    scen_caps = [decode_scenario_MK(scenarios[s], n, dims)[3] for s in active]

    model = Model(Gurobi.Optimizer)
    set_optimizer_attribute(model, "OutputFlag", 0)

    @variable(model, x[1:n], Bin)

    for k in 1:length(active), d in 1:dims
        @constraint(model, sum(scen_wt[k][d, i]*x[i] for i in 1:n) <= scen_caps[k][d])
    end

    obj_coeffs = [-sum(scen_pr[k][i] for k in 1:length(active)) for i in 1:n]
    @objective(model, Min, sum(obj_coeffs[i]*x[i] for i in 1:n))

    optimize!(model)

    wu = 0.0
    try; wu = MOI.get(backend(model), Gurobi.ModelAttribute("Work")); catch; end
    rt = solve_time(model)

    return termination_status(model) == MOI.OPTIMAL ? (objective_value(model), wu, rt) : (Inf, wu, rt)
end

# =============================================================================
# BATCH SUBSET COST — KS  (template model, Big-M relaxation for inactive scenarios)
# =============================================================================

function evaluate_subset_cost_batch_KS(
    subset_vectors::Vector{Vector{Int}},
    scenarios::Vector{Vector{Float64}},
    problem_data::Dict
)
    isempty(subset_vectors) && return Float64[], 0.0

    n = problem_data["n"]
    S = length(scenarios)

    scen_pr  = Vector{Vector{Float64}}(undef, S)
    scen_wt  = Vector{Vector{Float64}}(undef, S)
    scen_cap = Vector{Float64}(undef, S)
    M_s      = Vector{Float64}(undef, S)

    for s in 1:S
        pr, wt, cap = decode_scenario_KS(scenarios[s], n)
        scen_pr[s] = pr; scen_wt[s] = wt; scen_cap[s] = cap; M_s[s] = sum(wt)
    end

    model = Model(Gurobi.Optimizer)
    set_optimizer_attribute(model, "OutputFlag", 0)

    @variable(model, x[1:n], Bin)

    # All capacity constraints start relaxed (Big-M): RHS = cap_s + M_s
    cap_constrs = [
        @constraint(model, sum(scen_wt[s][i]*x[i] for i in 1:n) <= scen_cap[s] + M_s[s])
        for s in 1:S
    ]

    @objective(model, Min, 0.0)

    costs = Float64[]
    total_wu = 0.0
    total_rt = 0.0

    for sv in subset_vectors
        active_set = [s for s in 1:S if sv[s] == 1]

        # Tighten/relax capacity constraints
        for s in 1:S
            set_normalized_rhs(cap_constrs[s], sv[s] == 1 ? scen_cap[s] : scen_cap[s] + M_s[s])
        end

        if isempty(active_set)
            for i in 1:n; set_objective_coefficient(model, x[i], 0.0); end
            push!(costs, 0.0)
            continue
        end

        for i in 1:n
            set_objective_coefficient(model, x[i], -sum(scen_pr[s][i] for s in active_set))
        end

        optimize!(model)

        wu = 0.0
        try; wu = MOI.get(backend(model), Gurobi.ModelAttribute("Work")); catch; end
        total_wu += wu
        total_rt += solve_time(model)

        push!(costs, termination_status(model) == MOI.OPTIMAL ? objective_value(model) : Inf)
    end

    return costs, total_wu, total_rt
end

# =============================================================================
# BATCH SUBSET COST — MK
# =============================================================================

function evaluate_subset_cost_batch_MK(
    subset_vectors::Vector{Vector{Int}},
    scenarios::Vector{Vector{Float64}},
    problem_data::Dict
)
    isempty(subset_vectors) && return Float64[], 0.0, 0.0

    n    = problem_data["n"]
    dims = get(problem_data, "dims", MK_DIMS)
    S    = length(scenarios)

    scen_pr   = Vector{Vector{Float64}}(undef, S)
    scen_wt   = Vector{Matrix{Float64}}(undef, S)
    scen_caps = Vector{Vector{Float64}}(undef, S)
    M_sd      = Matrix{Float64}(undef, S, dims)

    for s in 1:S
        pr, wt, caps = decode_scenario_MK(scenarios[s], n, dims)
        scen_pr[s] = pr; scen_wt[s] = wt; scen_caps[s] = caps
        for d in 1:dims; M_sd[s, d] = sum(wt[d, :]); end
    end

    model = Model(Gurobi.Optimizer)
    set_optimizer_attribute(model, "OutputFlag", 0)

    @variable(model, x[1:n], Bin)

    cap_constrs = Array{ConstraintRef}(undef, S, dims)
    for s in 1:S, d in 1:dims
        cap_constrs[s, d] = @constraint(model,
            sum(scen_wt[s][d, i]*x[i] for i in 1:n) <= scen_caps[s][d] + M_sd[s, d])
    end

    @objective(model, Min, 0.0)

    costs = Float64[]
    total_wu = 0.0
    total_rt = 0.0

    for sv in subset_vectors
        active_set = [s for s in 1:S if sv[s] == 1]

        for s in 1:S, d in 1:dims
            set_normalized_rhs(cap_constrs[s, d],
                sv[s] == 1 ? scen_caps[s][d] : scen_caps[s][d] + M_sd[s, d])
        end

        if isempty(active_set)
            for i in 1:n; set_objective_coefficient(model, x[i], 0.0); end
            push!(costs, 0.0)
            continue
        end

        for i in 1:n
            set_objective_coefficient(model, x[i], -sum(scen_pr[s][i] for s in active_set))
        end

        optimize!(model)

        wu = 0.0
        try; wu = MOI.get(backend(model), Gurobi.ModelAttribute("Work")); catch; end
        total_wu += wu
        total_rt += solve_time(model)

        push!(costs, termination_status(model) == MOI.OPTIMAL ? objective_value(model) : Inf)
    end

    return costs, total_wu, total_rt
end

# =============================================================================
# SF PRICING TYPE 1 — Big-M capacity, q[i,s] = x[i]·π[s] via McCormick
#
# min  -Σ_{s,i} p_s[i] q[i,s]  -  Σ_s λ_s π[s]  -  μ
# s.t. Σ_i w_s[i] x[i] ≤ cap_s + M_s(1−π[s])   ∀s        (M_s = Σ_i w_s[i])
#      q[i,s] ≤ x[i],  q[i,s] ≤ π[s],  q[i,s] ≥ x[i]+π[s]−1
# =============================================================================

function sf_pricing_type1_KS(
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

    if is_mk
        scen_pr   = Vector{Vector{Float64}}(undef, S)
        scen_wt   = Vector{Matrix{Float64}}(undef, S)
        scen_caps = Vector{Vector{Float64}}(undef, S)
        M_sd      = Matrix{Float64}(undef, S, dims)
        for s in 1:S
            pr, wt, caps = decode_scenario_MK(scenarios[s], n, dims)
            scen_pr[s] = pr; scen_wt[s] = wt; scen_caps[s] = caps
            for d in 1:dims; M_sd[s, d] = sum(wt[d, :]); end
        end
    else
        scen_pr  = Vector{Vector{Float64}}(undef, S)
        scen_wt  = Vector{Vector{Float64}}(undef, S)
        scen_cap = Vector{Float64}(undef, S)
        M_s      = Vector{Float64}(undef, S)
        for s in 1:S
            pr, wt, cap = decode_scenario_KS(scenarios[s], n)
            scen_pr[s] = pr; scen_wt[s] = wt; scen_cap[s] = cap; M_s[s] = sum(wt)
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
            println(file, "PRICING TYPE 1 SF ($(is_mk ? "MK" : "KS")) — ITERATION $iteration")
            println(file, "="^80)
            println(file, "Timestamp: $(now())")
            println(file, "n=$n  S=$S")
            println(file, "="^80)
        end
        set_optimizer_attribute(model, "LogFile", log_file)
        set_optimizer_attribute(model, "LogToConsole", 0)
    end

    @variable(model, x[1:n], Bin)
    @variable(model, pi_var[1:S], Bin)
    @variable(model, q[1:n, 1:S], Bin)

    # Big-M capacity constraints
    if is_mk
        for s in 1:S, d in 1:dims
            @constraint(model,
                sum(scen_wt[s][d, i]*x[i] for i in 1:n) <=
                scen_caps[s][d] + M_sd[s, d]*(1 - pi_var[s]))
        end
    else
        for s in 1:S
            @constraint(model,
                sum(scen_wt[s][i]*x[i] for i in 1:n) <=
                scen_cap[s] + M_s[s]*(1 - pi_var[s]))
        end
    end

    # McCormick: q[i,s] = x[i] * pi_var[s]
    for s in 1:S, i in 1:n
        @constraint(model, q[i, s] <= x[i])
        @constraint(model, q[i, s] <= pi_var[s])
        @constraint(model, q[i, s] >= x[i] + pi_var[s] - 1)
    end

    @objective(model, Min,
        -sum(scen_pr[s][i]*q[i, s] for s in 1:S, i in 1:n) -
        sum(dual_lambda[s]*pi_var[s] for s in 1:S) - dual_mu)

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
        # Phase 1 empty pool: if Phase 1 was optimal, no improving column exists → proven.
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
# SF PRICING TYPE 2 — x_s[i,s] copy variables, direct capacity constraints
#
# min  -Σ_{s,i} p_s[i] x_s[i,s]  -  Σ_s λ_s π[s]  -  μ
# s.t. Σ_i w_s[i] x_s[i,s] ≤ cap_s                        ∀s
#      x_s[i,s] ≤ π[s]
#      x[i] − x_s[i,s] ∈ [−(1−π[s]),  1−π[s]]
# =============================================================================

function sf_pricing_type2_KS(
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

    if is_mk
        scen_pr   = Vector{Vector{Float64}}(undef, S)
        scen_wt   = Vector{Matrix{Float64}}(undef, S)
        scen_caps = Vector{Vector{Float64}}(undef, S)
        for s in 1:S
            pr, wt, caps = decode_scenario_MK(scenarios[s], n, dims)
            scen
            _pr[s] = pr; scen_wt[s] = wt; scen_caps[s] = caps
        end
    else
        scen_pr  = Vector{Vector{Float64}}(undef, S)
        scen_wt  = Vector{Vector{Float64}}(undef, S)
        scen_cap = Vector{Float64}(undef, S)
        for s in 1:S
            pr, wt, cap = decode_scenario_KS(scenarios[s], n)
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
            println(file, "PRICING TYPE 2 SF ($(is_mk ? "MK" : "KS")) — ITERATION $iteration")
            println(file, "="^80)
            println(file, "Timestamp: $(now())")
            println(file, "n=$n  S=$S")
            println(file, "="^80)
        end
        set_optimizer_attribute(model, "LogFile", log_file)
        set_optimizer_attribute(model, "LogToConsole", 1)
    end

    @variable(model, x[1:n], Bin)
    @variable(model, pi_var[1:S], Bin)
    @variable(model, x_s[1:n, 1:S], Bin)

    if is_mk
        for s in 1:S, d in 1:dims
            @constraint(model, sum(scen_wt[s][d, i]*x_s[i, s] for i in 1:n) <= scen_caps[s][d]*pi_var[s])
        end
    else
        for s in 1:S
            @constraint(model, sum(scen_wt[s][i]*x_s[i, s] for i in 1:n) <= scen_cap[s]*pi_var[s])
        end
    end

    for s in 1:S, i in 1:n
        @constraint(model, x_s[i, s] <= pi_var[s])
        @constraint(model, x[i] - x_s[i, s] <=  (1 - pi_var[s]))
        @constraint(model, x[i] - x_s[i, s] >= -(1 - pi_var[s]))
    end

    @objective(model, Min,
        -sum(scen_pr[s][i]*x_s[i, s] for s in 1:S, i in 1:n) -
        sum(dual_lambda[s]*pi_var[s] for s in 1:S) - dual_mu)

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
        # Phase 1 empty pool: if Phase 1 was optimal, no improving column exists → proven.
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

function build_pricing_model_SF_KS(
    scenarios, dual_lambda, dual_mu, problem_data,
    pricing_type, work_limit, opt_worklimit,
    use_solution_pool, return_nodes, log_file, iteration
)
    if pricing_type == 1
        analysis = Dict{Symbol, Any}()
        return sf_pricing_type1_KS(scenarios, dual_lambda, dual_mu, problem_data;
            use_solution_pool=use_solution_pool, return_nodes=return_nodes,
            work_limit=work_limit, opt_worklimit=opt_worklimit,
            analysis=analysis, log_file=log_file, iteration=iteration)
    elseif pricing_type == 2
        analysis = Dict{Symbol, Any}()
        return sf_pricing_type2_KS(scenarios, dual_lambda, dual_mu, problem_data;
            use_solution_pool=use_solution_pool, return_nodes=return_nodes,
            work_limit=work_limit, opt_worklimit=opt_worklimit,
            analysis=analysis, log_file=log_file, iteration=iteration)
    else
        error("Invalid pricing_type. Use 1 or 2.")
    end
end
