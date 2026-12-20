function maximal_windows(rings, limit=8)
    result = Tuple[]
    previous_right = -1
    for left in 0:length(rings)-1
        members = Int[]
        right = left
        while right < length(rings)
            ring = rings[right+1]
            candidate = vcat(members, right > left ? [ring.start] : Int[], collect(ring.customers))
            length(candidate) > limit && break
            members = candidate
            right += 1
        end
        if right > left && right != previous_right
            push!(result, (left, right, Tuple(sort(members))))
            previous_right = right
        end
    end
    result
end

_spliced(rings, left, right, replacement, z) = solution_from_rings(vcat(rings[1:left], replacement, rings[right+1:end]), z)

function _window_chainlet!(cache, P, a, b, members, z, entering, max_sorties, stats, counter)
    key = (objectid(P), a, b, members, Tuple(z[v+1] for v in (members..., b)), entering, "adaptive_all_sorties")
    if haskey(cache, key)
        touch!(cache, key)
    else
        replacement = solve_chainlet(P, a, b, members, z, entering; max_sorties=max_sorties)
        duration = replacement === nothing ? Inf : _local_time(P, replacement, z, entering)
        cacheput!(cache, key, (replacement, duration))
        _count(stats, counter)
    end
    cache[key]
end

function adaptive_step(P, solution, stats=nothing, cache=nothing; limit=8)
    1 <= limit <= 8 || throw(ArgumentError("CCS adaptive windows support at most eight interior customers"))
    rings = rings_from_solution(P, solution)
    score = evaluate(P, solution)
    pos = _positions(solution)
    cache = cache === nothing ? OrderedDict{Any,Any}() : cache
    best, gain = nothing, EPS
    for (left, right, members) in maximal_windows(rings, limit)
        a, b = rings[left+1].start, rings[right].end
        entering = score.W_dep[pos[a]+1]
        replacement, duration = _window_chainlet!(cache, P, a, b, members, solution.z, entering,
            min(limit ÷ 2, (length(members) + 1) ÷ 2), stats, "adaptive_dp_calls")
        delta = P.R * (score.tau_dep[pos[b]+1] - score.tau_dep[pos[a]+1] - duration)
        replacement !== nothing && delta > gain && ((best, gain) = ((left, right, replacement), delta))
    end
    best === nothing && return solution
    result = _spliced(rings, best..., solution.z)
    actual = evaluate(P, result).objective - score.objective
    (abs(actual - gain) > tolerance(score.objective) || actual <= EPS) && error("Adaptive chainlet delta mismatch")
    _count(stats, "adaptive_moves")
    result
end

function joint_window_step(P, solution, stats=nothing, cache=nothing; max_flips=2, limit=8)
    max_flips == 2 || throw(ArgumentError("CCS joint windows use at most two packing flips"))
    neutral(P) && return adaptive_step(P, solution, stats, cache; limit=limit)
    rings = rings_from_solution(P, solution)
    score = evaluate(P, solution)
    pos = _positions(solution)
    cache = cache === nothing ? OrderedDict{Any,Any}() : cache
    best, best_value = solution, score.objective
    for (left, right, members) in maximal_windows(rings, limit)
        a, b = rings[left+1].start, rings[right].end
        entering = score.W_dep[pos[a]+1]
        for count in 1:max_flips, flipped in combinations(members, count)
            z = collect(solution.z)
            mass = score.W_dep[end]
            for v in flipped
                mass += P.weights[v+1] * (1 - 2 * z[v+1])
                z[v+1] = 1 - z[v+1]
            end
            mass > P.W + EPS && continue
            z = Tuple(z)
            replacement, _ = _window_chainlet!(cache, P, a, b, members, z, entering,
                min(limit ÷ 2, (length(members) + 1) ÷ 2), stats, "joint_dp_calls")
            replacement === nothing && continue
            proposal = _spliced(rings, left, right, replacement, z)
            trial = evaluate(P, proposal).objective
            trial > best_value + EPS && ((best, best_value) = (proposal, trial))
        end
    end
    best !== solution && _count(stats, "joint_window_moves")
    best
end
