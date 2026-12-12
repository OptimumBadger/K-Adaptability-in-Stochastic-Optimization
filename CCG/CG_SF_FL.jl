# CG_SF_FL.jl
# Entry point for Facility Location Column Generation - Subset Formulation (SF)
# Usage: julia CG_SF_FL.jl <instance_file> <scenarios_file> <initial_subsets_file> <K> <S> [pricing_type] [unmet_pen] [scaling_factor] [capacity_factor]

using Printf
using Dates

# =============================================================================
# JSON OUTPUT HELPERS
# =============================================================================

function json_escape(value::String)
    escaped = replace(value, "\\" => "\\\\", "\"" => "\\\"", "\n" => "\\n", "\r" => "\\r", "\t" => "\\t")
    return "\"" * escaped * "\""
end

function json_value(x)
    if x === nothing
        return "null"
    elseif x isa Bool
        return x ? "true" : "false"
    elseif x isa Integer
        return string(x)
    elseif x isa AbstractFloat
        if isnan(x) || !isfinite(x)
            return "null"
        end
        return string(x)
    elseif x isa String
        return json_escape(x)
    elseif x isa AbstractVector
        return "[" * join([json_value(v) for v in x], ", ") * "]"
    elseif x isa Dict
        items = String[]
        for (k, v) in x
            push!(items, json_escape(string(k)) * ": " * json_value(v))
        end
        return "{" * join(items, ", ") * "}"
    else
        return json_escape(string(x))
    end
end

function write_json(path::String, data)
    open(path, "w") do io
        write(io, json_value(data))
        write(io, "\n")
    end
end

function extract_experiment_type(file_path::String)
    filename = lowercase(basename(file_path))
    if occursin("bernoulli", filename)
        return "bernoulli"
    elseif occursin("low", filename)
        return "low"
    elseif occursin("high", filename)
        return "high"
    end
    return "unknown"
end

# Include required files
include("CGUtilities.jl")
include("SubsetFormulation.jl")
include("FacilityLocationSF.jl")

# =============================================================================
# CALLABLE ENTRY POINT
# =============================================================================
# Runs one FL SF-CG solve for a single (instance, S, K, pricing_type) config
# and (by default) writes JSON summary + iteration files.  Batch drivers should
# call this rather than shelling out to the CLI so they avoid a fresh Julia
# startup per run.

function run_cg_sf_fl_once(instance_file::AbstractString,
                           scenarios_file::AbstractString,
                           initial_subsets_file::AbstractString,
                           K::Int,
                           S::Int;
                           pricing_type::Int=2,
                           unmet_pen::Real=15.0,
                           scaling_factor::Real=0.2,
                           capacity_factor::Real=0.3,
                           total_work_budget::Real=30000.0,
                           opt_worklimit::Real=DEFAULT_OPT_WORKLIMIT,
                           save_json::Bool=true,
                           results_dir::Union{AbstractString,Nothing}=nothing,
                           summary_filename::Union{AbstractString,Nothing}=nothing,
                           iterations_filename::Union{AbstractString,Nothing}=nothing)

    if !(pricing_type in [1, 2])
        error("pricing_type must be 1 or 2, got $pricing_type")
    end

    println("="^80)
    println("COLUMN GENERATION SF - FACILITY LOCATION")
    println("="^80)
    println("Instance: $instance_file")
    println("Scenarios file: $scenarios_file")
    if !occursin("L300", String(initial_subsets_file))
        # Non-fatal — allow non-L300 seed files (relaxed from the CLI's earlier hard error).
        println("⚠️  Note: initial_subsets_file is not an L300 file: $initial_subsets_file")
    end
    println("Initial subsets file: $initial_subsets_file")
    println("Parameters: K=$K, S=$S, pricing_type=$pricing_type")
    println("Problem parameters: unmet_pen=$unmet_pen, scaling_factor=$scaling_factor, capacity_factor=$capacity_factor")
    println("Solve   parameters: total_work_budget=$total_work_budget, opt_worklimit=$opt_worklimit")
    println("="^80)
    println()

    start_time = time()

    # Load instance data
    println("Loading instance data...")
    capacity, fixedcost, cost, demandmean = read_orlib_cap(String(instance_file))
    capacity = capacity .* capacity_factor

    fl_data = Dict(
        "capacity" => capacity,
        "fixedcost" => fixedcost,
        "cost" => cost,
        "demandmean" => demandmean,
        "nloc" => length(capacity),
        "ncust" => length(demandmean),
        "unmet_pen" => Float64(unmet_pen),
        "scaling_factor" => Float64(scaling_factor)
    )
    println("✅ Instance loaded: $(fl_data["nloc"]) facilities, $(fl_data["ncust"]) customers")
    println()

    # Load scenarios from file (slice to first S)
    println("Loading scenarios from file...")
    all_scenarios = load_scenarios_from_file(String(scenarios_file))
    if length(all_scenarios) < S
        error("Requested S = $S scenarios, but scenarios_file contains only $(length(all_scenarios)) scenarios.")
    end
    scenarios = all_scenarios[1:S]
    println("✅ Loaded $(length(all_scenarios)) scenarios from file, using first S = $S scenarios")
    println()

    # Load initial subsets from file (required)
    println("Loading initial subsets from file...")
    initial_subsets = Vector{Vector{Int}}()
    if !isfile(String(initial_subsets_file))
        error("Initial subsets file not found: $initial_subsets_file")
    end
    line_num_ref = Ref(0)
    skipped_indices_ref = Ref(0)
    open(String(initial_subsets_file), "r") do io
        for line in eachline(io)
            line_num_ref[] += 1
            if !isempty(strip(line))
                scenario_indices = [parse(Int, x) for x in split(strip(line))]
                binary_vec = zeros(Int, S)
                for idx in scenario_indices
                    if 1 <= idx <= S
                        binary_vec[idx] = 1
                    else
                        skipped_indices_ref[] += 1
                    end
                end
                push!(initial_subsets, binary_vec)
            end
        end
    end
    println("✅ Loaded $(length(initial_subsets)) initial subsets")
    if skipped_indices_ref[] > 0
        println("⚠️  Skipped $(skipped_indices_ref[]) scenario indices that were out of range [1, $S]")
    end
    if length(initial_subsets) > 0
        coverage = zeros(Int, S)
        for subset in initial_subsets, s in 1:S
            if subset[s] == 1; coverage[s] += 1; end
        end
        uncovered = [s for s in 1:S if coverage[s] == 0]
        if !isempty(uncovered)
            println("⚠️  WARNING: uncovered scenarios: $uncovered — master problem may be INFEASIBLE!")
        else
            println("✅ All $S scenarios are covered by at least one initial subset")
        end
    end
    println()

    # Create logs directory + files
    script_dir = @__DIR__
    logs_dir = joinpath(script_dir, "logs")
    isdir(logs_dir) || mkpath(logs_dir)
    timestamp = Dates.format(now(), "YYYYmmdd_HHMMSS")
    instance_name = replace(splitext(basename(String(instance_file)))[1], "." => "_")
    master_log_file  = joinpath(logs_dir, "CG_SF_FL_$(instance_name)_K$(K)_S$(S)_pt$(pricing_type)_master_$(timestamp).log")
    pricing_log_file = joinpath(logs_dir, "CG_SF_FL_$(instance_name)_K$(K)_S$(S)_pt$(pricing_type)_pricing_$(timestamp).log")
    for (lf, kind) in ((master_log_file, "MASTER"), (pricing_log_file, "PRICING"))
        open(lf, "w") do file
            println(file, "="^80)
            println(file, "COLUMN GENERATION SF - $kind LOGS")
            println(file, "="^80)
            println(file, "Instance: $instance_file")
            println(file, "K: $K, S: $S")
            println(file, "Pricing Type: $pricing_type")
            println(file, "Started: $(now())")
            println(file, "="^80)
        end
    end
    println("Log files:")
    println("  Master: $master_log_file")
    println("  Pricing: $pricing_log_file")
    println()

    # Run column generation
    println("Starting SF column generation algorithm...")
    println()
    results = sf_column_generation_algorithm(
        scenarios,
        initial_subsets,
        fl_data,
        K,
        typemax(Int);  # max_iterations — effectively unlimited; terminate only on CG convergence or work/time budget (matches Knapsack SF drivers)
        evaluate_subset_cost = evaluate_subset_cost_FL,
        evaluate_subset_cost_batch = evaluate_subset_cost_batch_template_FL,
        build_pricing_model = build_pricing_model_SF_FL,
        pricing_type = pricing_type,
        use_solution_pool = true,
        total_work_budget = Float64(total_work_budget),
        opt_worklimit = Float64(opt_worklimit),
        master_log_file = master_log_file,
        pricing_log_file = pricing_log_file,
        # CG convergence tolerance in absolute objective units. Set to 1.0 for
        # facility location (the core default of 0.01 is tuned to the knapsack
        # objective scale); matches the tolerance CG_AF_FL.jl inherits.
        convergence_tol = 1.0
    )

    # Assemble summary + iteration payloads
    experiment = extract_experiment_type(String(scenarios_file))
    instance_tag = replace(splitext(basename(String(instance_file)))[1], "." => "_")
    t_match = match(r"_T(\d+)_", String(initial_subsets_file))
    T = t_match === nothing ? nothing : parse(Int, t_match.captures[1])
    t_str = T === nothing ? "Tunknown" : "T$(T)"

    elapsed = time() - start_time
    total_wu = get(results, "total_master_work_units", 0.0) +
               get(results, "total_pricing_work_units", 0.0) +
               get(results, "total_update_work_units",  0.0)
    total_rt = get(results, "total_master_runtime", 0.0) +
               get(results, "total_pricing_runtime", 0.0) +
               get(results, "total_update_runtime",  0.0)

    summary = Dict(
        "instance"                 => basename(String(instance_file)),
        "experiment"               => experiment,
        "S"                        => S,
        "K"                        => K,
        "T"                        => T,
        "pricing_type"             => pricing_type,
        "opt_worklimit"            => Float64(opt_worklimit),
        "total_work_budget"        => Float64(total_work_budget),
        "status"                   => get(results, "status", nothing),
        "iterations"               => results["iterations"],
        "total_subsets_added"      => results["total_subsets_added"],
        "final_objective_lp"       => results["final_objective_lp"],
        "final_objective_ip"       => get(results, "final_objective_ip", nothing),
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

    # Build per-iteration detail table (AF-equivalent schema, plus dual_lambda).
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

    if save_json
        project_root = dirname(@__DIR__)
        out_dir = results_dir === nothing ?
                  joinpath(project_root, "Results", "Facility_Location", "CG") :
                  String(results_dir)
        mkpath(out_dir)
        default_summary = "cg_sf_results_$(instance_tag)_S$(S)_K$(K)_$(t_str)_$(experiment).json"
        default_iters   = "cg_sf_iterations_$(instance_tag)_S$(S)_K$(K)_$(t_str)_$(experiment).json"
        sum_name = summary_filename    === nothing ? default_summary : String(summary_filename)
        itr_name = iterations_filename === nothing ? default_iters   : String(iterations_filename)
        summary_file   = joinpath(out_dir, sum_name)
        iteration_file = joinpath(out_dir, itr_name)
        write_json(summary_file, summary)
        write_json(iteration_file, iteration_details)
        println("📁 CG SF results JSON  saved to: $summary_file")
        println("📁 CG SF iteration JSON saved to: $iteration_file")
    end

    # Console summary
    println("\n" * "="^80)
    println("COLUMN GENERATION SF RESULTS")
    println("="^80)
    println("Status: $(get(results, "status", "unknown"))")
    println("Iterations: $(results["iterations"])")
    println("Final objective (LP): $(round(results["final_objective_lp"], digits=2))")
    if haskey(results, "final_objective_ip")
        println("Final objective (IP): $(round(results["final_objective_ip"], digits=2))")
        if results["final_objective_lp"] != Inf && results["final_objective_ip"] != Inf
            gap = results["final_objective_ip"] - results["final_objective_lp"]
            gap_pct = gap / results["final_objective_lp"] * 100
            println("Gap (IP - LP): $(round(gap, digits=2)) ($(round(gap_pct, digits=2))%)")
        end
    end
    println("Total subsets added: $(results["total_subsets_added"])")
    println("Total pricing work units: $(round(results["total_pricing_work_units"], digits=2))")
    println("Total pricing runtime  (s): $(round(get(results, "total_pricing_runtime", 0.0), digits=2))")
    println("Elapsed (wallclock)    (s): $(round(elapsed, digits=2))")
    println("="^80)

    return summary
end

# =============================================================================
# COMMAND-LINE INTERFACE
# =============================================================================

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) < 5
        println("❌ Error: Incorrect number of arguments!")
        println("Usage: julia CG_SF_FL.jl <instance_file> <scenarios_file> <initial_subsets_file> <K> <S> [pricing_type] [unmet_pen] [scaling_factor] [capacity_factor]")
        println("\nArguments:")
        println("  instance_file: Instance file path (e.g., Facility_Location/instances/cap91.txt)")
        println("  scenarios_file: File containing SAA samples (e.g., Samples/FL/Scenarios/S300_bernoulli.txt)")
        println("  initial_subsets_file: File containing initial subset vectors (π vectors) - required")
        println("  K: Number of subsets to select")
        println("  S: Number of scenarios (should match scenarios_file)")
        println("  pricing_type: 1 or 2 (default: 2)")
        println("  unmet_pen: Unmet demand penalty (default: 15.0)")
        println("  scaling_factor: Scaling factor for transportation cost (default: 0.2)")
        println("  capacity_factor: Capacity factor (default: 0.3)")
        exit(1)
    end

    instance_file        = ARGS[1]
    scenarios_file       = ARGS[2]
    initial_subsets_file = ARGS[3]
    K                    = parse(Int, ARGS[4])
    S                    = parse(Int, ARGS[5])
    pricing_type         = length(ARGS) > 5 ? parse(Int, ARGS[6]) : 2
    unmet_pen            = length(ARGS) > 6 ? parse(Float64, ARGS[7]) : 15.0
    scaling_factor       = length(ARGS) > 7 ? parse(Float64, ARGS[8]) : 0.2
    capacity_factor      = length(ARGS) > 8 ? parse(Float64, ARGS[9]) : 0.3

    run_cg_sf_fl_once(instance_file, scenarios_file, initial_subsets_file, K, S;
                      pricing_type    = pricing_type,
                      unmet_pen       = unmet_pen,
                      scaling_factor  = scaling_factor,
                      capacity_factor = capacity_factor)
end

