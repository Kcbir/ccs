struct Result
    solution::Solution
    objective::Float64
    initial_objective::Float64
    time::Float64
    profit::Float64
    seconds::Float64
    setup_seconds::Float64
    time_to_best::Float64
    iterations::Int
    initializer::String
    seed::Int
    stats::Dict{String,Any}
    trace::Vector{Tuple{Float64,Float64}}
end
Result(solution, objective, initial_objective, time, profit, seconds, setup_seconds, time_to_best, iterations, initializer, seed) =
    Result(solution, objective, initial_objective, time, profit, seconds, setup_seconds, time_to_best, iterations, initializer, seed,
           Dict{String,Any}(), Tuple{Float64,Float64}[])

function to_dict(result::Result)
    data = Dict(string(k) => deepcopy(getfield(result, k)) for k in fieldnames(Result))
    data["solution"] = Dict("truck" => result.solution.truck, "sorties" => result.solution.sorties, "z" => result.solution.z)
    data
end

function warmup()
    xy = [0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 0.0]
    distances = [sqrt(sum((xy[i, k] - xy[j, k])^2 for k in 1:2)) for i in 1:4, j in 1:4]
    P = Problem(2, xy, distances, [0.0, 1.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0], 10.0, 1.0, 0.5, 2.0, 1.0)
    z = (0, 1, 1, 0)
    example = Solution((1, 2), (), z)
    split(P, (0, 1, 2, 3), z)
    solve_chainlet(P, 0, 3, (1, 2), z, 0.0)
    schedule_ordered(P, (1,), (2,), z)
    value(PackingScorer(P, example), z)
    exact_pack(P, example, ())
    typed_step(P, example)
    nothing
end

function solve(P; seed=0, B=64, failure_limit=B, initializer="lkh", lkh_binary=nothing, compile_kernels=true,
               chainlet_size=8, packing_window=12, time_limit=Inf, log=false, progress=nothing, must_collect=())
    search(Q, offset=0.0) = solve_iterated(Q; seed=seed, failure_limit=failure_limit, initializer=initializer, lkh_binary=lkh_binary,
        compile_kernels=compile_kernels, chainlet_size=chainlet_size, packing_window=packing_window, time_limit=time_limit,
        log=log, log_offset=offset, progress=progress)
    required = _required_items(P, must_collect)
    isempty(required) ? search(P) : _collecting(search, P, required)
end

function _required_items(P, must_collect)
    nodes = must_collect in ("all", :all) ? collect(1:P.n) : unique(Int.(collect(must_collect)))
    isempty(nodes) && return nodes
    has_items(P) || throw(ArgumentError("must_collect needs a problem with items"))
    all(in(1:P.n), nodes) || throw(ArgumentError("must_collect lists customers, numbered 1 to $(P.n)"))
    sum(P.weights[node+1] for node in nodes) <= P.W + EPS || throw(ArgumentError("The items in must_collect weigh more than the capacity"))
    nodes
end

function _collecting(search, P, required)
    bonus = exp2(ceil(log2(P.R * nearest_length(P.dist) / P.v_min + sum(P.profits) + 1.0)))
    profits = copy(P.profits)
    profits[required.+1] .+= bonus
    offset = bonus * length(required)
    r = search(replace_problem(P; profits=profits), offset)
    left = [node for node in required if r.solution.z[node+1] == 0]
    isempty(left) || throw(ArgumentError("CCS could not fit the items of customers $left; try a larger capacity"))
    final = evaluate(P, r.solution)
    Result(r.solution, final.objective, r.initial_objective - offset, final.time, final.profit, r.seconds, r.setup_seconds,
           r.time_to_best, r.iterations, r.initializer, r.seed, r.stats, [(t, value - offset) for (t, value) in r.trace])
end
