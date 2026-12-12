# RecoursePenalty.jl
# Per-instance recourse α for the Knapsack pipeline.
#
#   α(instance) = PENALTY_K · (Σ profits / Σ capacities)
#
# For each problem type (KS, MK) we store one vector of 12 ratios (one per base
# instance) in the order:
#   1 → n=10, inst=1
#   2 → n=20, inst=1
#   3 → n=20, inst=2
#   4 → n=30, inst=1
#   5 → n=30, inst=2
#   6 → n=30, inst=3
#   7 → n=40, inst=1
#   8 → n=40, inst=2
#   9 → n=40, inst=3
#  10 → n=50, inst=1
#  11 → n=50, inst=2
#  12 → n=50, inst=3
#
# `alpha[1]` is the KS vector, `alpha[2]` is the MK vector.
# Consumer scripts call `get_alpha(:KS or :MK, n, inst)` to fetch α for a base
# instance — never index `alpha` directly.

const PENALTY_K = 2.0

const _KS_RATIOS = [27.976444, 15.736364, 8.684665, 14.572500, 11.658000, 11.658000,
                    14.529167,  0.678927, 9.176316, 10.122353, 28.121250, 5.736000]

const _MK_RATIOS = [6.326332, 4.555263, 1.557923, 2.241923, 1.750450, 2.158889,
                    1.676442, 0.150857, 1.668421, 1.623396, 7.030312, 1.763115]

const alpha = [PENALTY_K .* _KS_RATIOS, PENALTY_K .* _MK_RATIOS]

# (n, inst_idx) → flat index 1..12
const _INSTANCE_INDEX = Dict(
    (10, 1) => 1,
    (20, 1) => 2,  (20, 2) => 3,
    (30, 1) => 4,  (30, 2) => 5,  (30, 3) => 6,
    (40, 1) => 7,  (40, 2) => 8,  (40, 3) => 9,
    (50, 1) => 10, (50, 2) => 11, (50, 3) => 12,
)

"""
    get_alpha(problem_type::Symbol, n::Int, inst::Int) -> Float64

Return α for the given base instance. `problem_type` must be `:KS` or `:MK`.
"""
function get_alpha(problem_type::Symbol, n::Int, inst::Int)
    haskey(_INSTANCE_INDEX, (n, inst)) || error("Unknown (n, inst) = ($n, $inst)")
    idx = _INSTANCE_INDEX[(n, inst)]
    if problem_type == :KS
        return alpha[1][idx]
    elseif problem_type == :MK
        return alpha[2][idx]
    else
        error("Unknown problem_type: $problem_type. Use :KS or :MK.")
    end
end

"""
    get_alpha_for_file(problem_type::Symbol, file_basename::String) -> Float64

Parse n and instance index from a filename like `KS_n10_S100_1.txt` and return α.
"""
function get_alpha_for_file(problem_type::Symbol, file_basename::String)
    m = match(r"^(?:KS|MK)_n(\d+)_S\d+_(\d+)\.txt$", file_basename)
    m === nothing && error("Unexpected instance filename: $file_basename")
    return get_alpha(problem_type, parse(Int, m.captures[1]), parse(Int, m.captures[2]))
end

"""
    get_ratio(problem_type::Symbol, n::Int, inst::Int) -> Float64

Return the raw ratio (Σ profits / Σ capacities) before applying `PENALTY_K`.
Useful for α sweeps where the multiplier `k` is chosen at run time — the caller
computes `α = k * get_ratio(...)`.
"""
function get_ratio(problem_type::Symbol, n::Int, inst::Int)
    haskey(_INSTANCE_INDEX, (n, inst)) || error("Unknown (n, inst) = ($n, $inst)")
    idx = _INSTANCE_INDEX[(n, inst)]
    if problem_type == :KS
        return _KS_RATIOS[idx]
    elseif problem_type == :MK
        return _MK_RATIOS[idx]
    else
        error("Unknown problem_type: $problem_type. Use :KS or :MK.")
    end
end

function get_ratio_for_file(problem_type::Symbol, file_basename::String)
    m = match(r"^(?:KS|MK)_n(\d+)_S\d+_(\d+)\.txt$", file_basename)
    m === nothing && error("Unexpected instance filename: $file_basename")
    return get_ratio(problem_type, parse(Int, m.captures[1]), parse(Int, m.captures[2]))
end
