include("packing_kernels.jl")

struct PackingScorer
    P::Problem
    route::Vector{Int}
    land::Vector{Int}
    launches::Vector{Int}
end
function PackingScorer(P, solution)
    route = Int[solution.route...]
    land, launches = fill(-1, length(route)), fill(-1, length(route))
    pos = Dict(v => i - 1 for (i, v) in enumerate(solution.route))
    for (a, k, b) in solution.sorties
        land[pos[b]+1] = k
        launches[pos[b]+1] = pos[a]
    end
    PackingScorer(P, route, land, launches)
end

function value(scorer::PackingScorer, z)
    P = scorer.P
    _fixed_schedule_value(scorer.route, scorer.land, scorer.launches, P.dist, P.weights, P.profits,
        P.W, P.v_max, speed_slope(P), P.v_D, P.WD, P.R, Int[z...])
end

function exact_pack(P, solution, nodes=nothing)
    score = evaluate(P, solution)
    nodes = nodes === nothing ? Tuple(1:P.n) : Tuple(nodes)
    (length(nodes) <= 12 && allunique(nodes) && all(v -> v isa Integer && 1 <= v <= P.n, nodes)) ||
        throw(ArgumentError("CCS packing windows support at most twelve distinct customers"))
    scorer = PackingScorer(P, solution)
    optimum, z = _packing_kernel(scorer.route, scorer.land, scorer.launches, P.dist, P.weights, P.profits,
        P.W, P.v_max, speed_slope(P), P.v_D, P.WD, P.R, Int[solution.z...], Int[nodes...])
    optimum <= score.objective + EPS && return solution
    result = Solution(solution.truck, solution.sorties, Tuple(z))
    abs(evaluate(P, result).objective - optimum) <= tolerance(optimum) || error("Packing enumeration disagrees with evaluator")
    result
end

packing_audit_step(P, solution; window=12) = _packing_audit_step(P, solution, exact_pack; window=window)

function _packing_audit_step(P, solution, pack; window=12)
    neutral(P) && return solution
    P.n <= window && return pack(P, solution)
    pos = _pickup_positions(solution)
    order = sort(collect(1:P.n); by=v -> (pos[v], v))
    best, best_value = solution, evaluate(P, solution).objective
    for start in 0:max(1, window ÷ 2):P.n-1
        proposal = pack(P, solution, order[start+1:min(start + window, P.n)])
        score = evaluate(P, proposal).objective
        score > best_value + EPS && ((best, best_value) = (proposal, score))
    end
    best
end
