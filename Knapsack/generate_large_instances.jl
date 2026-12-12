using Random

const S_VALUES_LARGE = [25, 30]
const N_VALUES_LARGE = [15, 20, 25, 30, 50]
const NUM_INSTANCES  = 10

function generate_knapsack_instance(n::Int, S::Int, rng::AbstractRNG)
    profits    = [round(rand(rng), digits=3) for s in 1:S, i in 1:n]
    weights    = [round(rand(rng), digits=3) for s in 1:S, i in 1:n]
    capacities = [round(0.75 * sum(weights[s, :]), digits=3) for s in 1:S]
    return profits, weights, capacities
end

function write_knapsack_instance(path::String, n::Int, S::Int, profits, weights, capacities)
    open(path, "w") do f
        println(f, "n=$n S=$S")
        for s in 1:S
            println(f, "# scenario $s")
            println(f, "profits: ",  join(profits[s, :],  " "))
            println(f, "weights: ",  join(weights[s, :],  " "))
            println(f, "capacity: $(capacities[s])")
        end
    end
end

out_dir = joinpath(@__DIR__, "instances", "KS_Large")
mkpath(out_dir)

total = length(S_VALUES_LARGE) * length(N_VALUES_LARGE) * NUM_INSTANCES
println("Generating $total large KS instances → $out_dir")

nwritten = 0
for S in S_VALUES_LARGE, n in N_VALUES_LARGE, inst in 1:NUM_INSTANCES
    rng = MersenneTwister(hash((S, n, inst)))
    profits, weights, capacities = generate_knapsack_instance(n, S, rng)
    path = joinpath(out_dir, "KS_n$(n)_S$(S)_$(inst).txt")
    write_knapsack_instance(path, n, S, profits, weights, capacities)
    global nwritten += 1
end

println("Done. $nwritten instances written.")
