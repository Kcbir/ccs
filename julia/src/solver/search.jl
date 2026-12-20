_positions(s) = Dict(node => p - 1 for (p, node) in enumerate(s.route))

function _pickup_positions(s)
    pos = _positions(s)
    for (_, target, endpoint) in s.sorties
        pos[target] = pos[endpoint]
    end
    pos
end

function _ring_mass(P, ring, z)
    mass = sum((pickup(P, z, node) for node in ring.truck[2:end]); init=0.0)
    ring.target >= 0 && (mass += pickup(P, z, ring.target))
    Float64(mass)
end

function _local_time(P, rings, z, entering_load)
    load, elapsed = Float64(entering_load), 0.0
    slope = speed_slope(P)
    for ring in rings
        truck_time = 0.0
        for (a, b) in zip(ring.truck, ring.truck[2:end])
            speed = P.v_max - slope * load
            speed <= 0 && return Inf
            truck_time += dist(P, a, b) / speed
            load += pickup(P, z, b)
        end
        if ring.target >= 0
            target = ring.target
            flight = dist(P, ring.start, target) + dist(P, target, ring.end)
            (P.v_D <= 0 || flight > P.ED + EPS || pickup(P, z, target) > P.WD + EPS) && return Inf
            truck_time = max(truck_time, flight / P.v_D)
            load += pickup(P, z, target)
        end
        load > P.W + EPS && return Inf
        elapsed += truck_time
    end
    Float64(elapsed)
end

function micro_optimize(P, solution, deadline=nothing, stats=nothing; cache=nothing, cache_limit=4096)
    current = solution
    score = evaluate(P, current)
    cache_limit >= 1 || throw(ArgumentError("Micro cache limit must be positive"))
    cache = cache === nothing ? OrderedDict{Any,Any}() : cache
    while !_expired(deadline)
        rings = rings_from_solution(P, current)
        pos = _positions(current)
        best, best_gain = nothing, EPS
        windows = length(rings) == 1 ? [(0, 1)] : [(i, 2) for i in 0:length(rings)-2]
        for (index, width) in windows
            _expired(deadline) && break
            left, right = rings[index+1], rings[index+width]
            members = width == 1 ? left.customers : (left.customers..., left.end, right.customers...)
            customers = Tuple(sort(collect(Set(members))))
            length(customers) > 8 && continue
            entering = score.W_dep[pos[left.start]+1]
            key = (objectid(P), left.start, right.end, customers, Tuple(current.z[node+1] for node in (customers..., right.end)), entering)
            if !haskey(cache, key)
                _count(stats, "micro_dp_calls")
                replacement = solve_chainlet(P, left.start, right.end, customers, current.z, entering; max_sorties=2)
                duration = replacement === nothing ? Inf : _local_time(P, replacement, current.z, entering)
                cacheput!(cache, key, (replacement, duration), cache_limit)
            else
                touch!(cache, key)
                _count(stats, "micro_cache_hits")
            end
            replacement, duration = cache[key]
            gain = P.R * (score.tau_dep[pos[right.end]+1] - score.tau_dep[pos[left.start]+1] - duration)
            replacement !== nothing && gain > best_gain && ((best_gain, best) = (gain, (index, width, replacement)))
        end
        best === nothing && break
        index, width, replacement = best
        proposal = solution_from_rings(vcat(rings[1:index], replacement, rings[index+width+1:end]), current.z)
        proposal_score = try_evaluate(P, proposal)
        (proposal_score === nothing || proposal_score.objective <= score.objective + EPS) && break
        current, score = proposal, proposal_score
        _count(stats, "micro_moves")
    end
    current
end

function _with_route(solution, route; sorties=solution.sorties)
    pos = Dict(node => p - 1 for (p, node) in enumerate(route))
    flights = sort!(collect(sorties); by=f -> pos[f[1]])
    Solution(route[2:end-1], flights, solution.z)
end

_neighbors(candidates, node) = candidates === nothing ? nothing : Set(Int(other) for other in candidates[node+1])

function _sync_positions(solution)
    pos = _positions(solution)
    airborne = Set{Int}()
    for (launch, _, land) in solution.sorties
        union!(airborne, pos[launch]+1:pos[land]-1)
    end
    [p for p in 0:length(solution.route)-1 if !(p in airborne)]
end

const Block = Tuple{Vector{Int},Int}

function _ring_blocks(solution)
    route = solution.route
    sync = _sync_positions(solution)
    targets = Dict(launch => target for (launch, target, _) in solution.sorties)
    Block[(collect(Int, route[a+1:b]), get(targets, route[a+1], -1)) for (a, b) in zip(sync, sync[2:end])]
end

function _blocks_solution(solution, blocks::Vector{Block})
    route = Int[node for (nodes, _) in blocks for node in nodes]
    push!(route, solution.route[end])
    sorties = NTuple{3,Int}[]
    for (index, (nodes, target)) in enumerate(blocks)
        if target >= 0
            endpoint = index < length(blocks) ? blocks[index+1][1][1] : route[end]
            push!(sorties, (nodes[1], target, endpoint))
        end
    end
    Solution(route[2:end-1], sorties, solution.z)
end

function _route_proposals(solution, candidates)
    proposals = Tuple[]
    route = collect(solution.route)
    pos = _positions(solution)
    internal = [p for p in _sync_positions(solution) if 0 < p < length(route) - 1]
    for (index, left) in enumerate(internal)
        adjacent = _neighbors(candidates, route[left])
        for right in internal[index+1:end]
            adjacent !== nothing && !(route[right+1] in adjacent) && continue
            flights = NTuple{3,Int}[]
            changed = Set(route[left+1:right+1])
            for (launch, target, land) in solution.sorties
                a, b = pos[launch], pos[land]
                if left <= a && b <= right
                    launch, land = land, launch
                    push!(changed, target)
                elseif b == left && a < left
                    land = route[right+1]
                    push!(changed, target)
                elseif a == right && b > right
                    launch = route[left+1]
                    push!(changed, target)
                end
                push!(flights, (launch, target, land))
            end
            reversed = vcat(route[1:left], reverse(route[left+1:right+1]), route[right+2:end])
            push!(proposals, (_with_route(solution, reversed; sorties=flights), changed, "two_opt_moves"))
        end
    end
    blocks = _ring_blocks(solution)
    for left in 1:length(blocks)-1, width in 1:min(3, length(blocks) - left)
        right = left + width
        block = blocks[left+1:right]
        adjacent = _neighbors(candidates, block[1][1][1])
        for destination in 1:length(blocks)
            left <= destination <= right && continue
            before = blocks[destination][1][end]
            adjacent !== nothing && !(before in adjacent) && continue
            shortened = vcat(blocks[1:left], blocks[right+1:end])
            at = destination < left ? destination : destination - width
            proposal = _blocks_solution(solution, vcat(shortened[1:at], block, shortened[at+1:end]))
            changed = Set(node for (nodes, _) in block for node in nodes)
            union!(changed, (target for (_, target) in block if target >= 0))
            union!(changed, (target for (launch, target, land) in proposal.sorties if !((launch, target, land) in solution.sorties)))
            push!(proposals, (proposal, changed, "or_opt_moves"))
        end
    end
    proposals
end

function _inline_flips(P, solution, score, nodes, deadline, stats)
    neutral(P) && return solution, score
    scorer = PackingScorer(P, solution)
    pickup_at = _pickup_positions(solution)
    for node in sort(collect(nodes); by=item -> (pickup_at[item], item))
        _expired(deadline) && break
        node in (0, P.sink) && continue
        z = collect(solution.z)
        z[node+1] = 1 - z[node+1]
        screened = value(scorer, z)
        _count(stats, "tail_evaluations")
        screened <= score.objective + EPS && continue
        proposal = Solution(solution.truck, solution.sorties, z)
        trial = try_evaluate(P, proposal, score, pickup_at[node])
        (trial === nothing || abs(trial.objective - screened) > tolerance(screened)) && error("Packing screening disagrees with full evaluation")
        if trial.objective > score.objective + EPS
            solution, score = proposal, trial
            _count(stats, "inline_flips")
        end
    end
    solution, score
end

function _boundary_search(P, solution, score, candidates, deadline, stats, coordinate=true)
    for (proposal, moved, kind) in _route_proposals(solution, candidates)
        _expired(deadline) && break
        trial = try_evaluate(P, proposal)
        _count(stats, "boundary_evaluations")
        trial === nothing && continue
        coordinate && ((proposal, trial) = _inline_flips(P, proposal, trial, moved, deadline, stats))
        if trial.objective > score.objective + EPS
            _count(stats, kind)
            return proposal, trial
        end
    end
    solution, score
end

function _relocate(P, rings, z, source, destination, node, deadline, stats=nothing; cache=nothing)
    result = Ring[]
    entering = 0.0
    for (i, ring) in enumerate(rings)
        index = i - 1
        _expired(deadline) && return nothing
        if index == source || index == destination
            customers = Int[ring.customers...]
            index == source ? deleteat!(customers, findfirst(==(node), customers)) : push!(customers, node)
            length(customers) > 8 && return nothing
            customers = Tuple(customers)
            key = (ring.start, ring.end, customers, Tuple(z[v+1] for v in (customers..., ring.end)), entering)
            if cache !== nothing && haskey(cache, key)
                replacement = touch!(cache, key)
                _count(stats, "relocation_cache_hits")
            else
                replacement = solve_chainlet(P, ring.start, ring.end, customers, z, entering; max_sorties=2)
                cache === nothing || cacheput!(cache, key, replacement, 1 << 16)
                _count(stats, "relocation_dp_calls")
            end
            replacement === nothing && return nothing
        else
            replacement = (ring,)
        end
        append!(result, replacement)
        entering += sum(_ring_mass(P, item, z) for item in replacement)
        entering > P.W + EPS && return nothing
    end
    solution_from_rings(result, z)
end

function _relocation_search(P, solution, score, candidates, deadline, stats, coordinate=true; cache=nothing)
    rings = rings_from_solution(P, solution)
    owners = Dict{Int,Set{Int}}()
    for (i, ring) in enumerate(rings)
        for node in ring.truck
            push!(get!(owners, node, Set{Int}()), i - 1)
        end
        ring.target >= 0 && push!(get!(owners, ring.target, Set{Int}()), i - 1)
    end
    for (i, ring) in enumerate(rings), node in ring.customers
        source = i - 1
        neighbors = _neighbors(candidates, node)
        destinations = neighbors === nothing ? Set(0:length(rings)-1) : Set{Int}()
        if neighbors !== nothing
            for other in neighbors
                union!(destinations, get(owners, other, Set{Int}()))
            end
        end
        delete!(destinations, source)
        for destination in sort(collect(destinations))
            length(rings[destination+1].customers) >= 8 && continue
            best = nothing
            for bit in (coordinate ? (0, 1) : (solution.z[node+1],))
                _expired(deadline) && break
                z = collect(solution.z)
                z[node+1] = bit
                sum((pickup(P, z, j) for j in 1:P.n); init=0.0) > P.W + EPS && continue
                proposal = _relocate(P, rings, Tuple(z), source, destination, node, deadline, stats; cache=cache)
                proposal === nothing && continue
                trial = try_evaluate(P, proposal)
                if trial !== nothing && trial.objective > score.objective + EPS
                    (best === nothing || trial.objective > best[2].objective) && (best = (proposal, trial))
                end
            end
            if best !== nothing
                _count(stats, "relocation_moves")
                return best
            end
            _expired(deadline) && return solution, score
        end
    end
    solution, score
end

function knapsack_polish(P, solution, deadline=nothing, stats=nothing; strict=false)
    score = evaluate(P, solution)
    neutral(P) && return solution
    scorer = PackingScorer(P, solution)
    pickup_at = _pickup_positions(solution)
    nodes = sort(collect(1:P.n); by=node -> (pickup_at[node], node))
    solution, score = _inline_flips(P, solution, score, nodes, deadline, stats)
    while !_expired(deadline)
        selected = sort([node for node in nodes if solution.z[node+1] != 0]; by=node -> (pickup_at[node], -P.weights[node+1], node))
        unselected = sort([node for node in nodes if solution.z[node+1] == 0]; by=node -> (-pickup_at[node], P.weights[node+1], node))
        improved = false
        for early in selected
            for late in unselected
                _expired(deadline) && return solution
                !strict && (P.weights[early+1] < P.weights[late+1] || pickup_at[early] > pickup_at[late]) && continue
                z = collect(solution.z)
                z[early+1], z[late+1] = 0, 1
                screened = value(scorer, z)
                _count(stats, "tail_evaluations")
                screened <= score.objective + EPS && continue
                proposal = Solution(solution.truck, solution.sorties, z)
                trial = try_evaluate(P, proposal, score, min(pickup_at[early], pickup_at[late]))
                (trial === nothing || abs(trial.objective - screened) > tolerance(screened)) && error("Packing exchange screening disagrees with full evaluation")
                if trial.objective > score.objective + EPS
                    solution, score = proposal, trial
                    _count(stats, "exchange_moves")
                    improved = true
                    break
                end
            end
            improved && break
        end
        improved || break
        solution, score = _inline_flips(P, solution, score, nodes, deadline, stats)
    end
    solution
end

function _ordered_search(P, solution, score, deadline, stats, coordinate=true, strict=false)
    _expired(deadline) && return solution, score
    launch_pos = _positions(solution)
    targets = Tuple(f[2] for f in sort(collect(solution.sorties); by=f -> launch_pos[f[1]]))
    if !isempty(targets)
        proposal = schedule_ordered(P, solution.truck, targets, solution.z)
        _count(stats, "m5_calls")
        trial = proposal === nothing ? nothing : try_evaluate(P, proposal)
        if trial !== nothing
            coordinate && ((proposal, trial) = _inline_flips(P, proposal, trial, targets, deadline, stats))
            if trial.objective > score.objective + EPS
                solution, score = proposal, trial
                _count(stats, "m5_moves")
            end
        end
    end
    (_expired(deadline) || isempty(solution.truck)) && return solution, score
    route = solution.route
    pos = _positions(solution)
    detour(node) = dist(P, route[pos[node]], node) + dist(P, node, route[pos[node]+2]) - dist(P, route[pos[node]], route[pos[node]+2])
    possible = sort(collect(solution.truck); by=node -> (-detour(node), node))
    strict || (possible = possible[1:min(12, length(possible))])
    ordered = [(pos[launch], 0, target) for (launch, target, _) in solution.sorties]
    for node in possible
        _expired(deadline) && break
        truck = Tuple(other for other in solution.truck if other != node)
        target_order = Tuple(item[3] for item in sort(vcat(ordered, [(pos[node], 1, node)])))
        best = nothing
        for bit in (coordinate ? (0, 1) : (solution.z[node+1],))
            _expired(deadline) && break
            z = collect(solution.z)
            z[node+1] = bit
            proposal = schedule_ordered(P, truck, target_order, Tuple(z))
            _count(stats, "m10_calls")
            trial = proposal === nothing ? nothing : try_evaluate(P, proposal)
            if trial !== nothing && trial.objective > score.objective + EPS
                (best === nothing || trial.objective > best[2].objective) && (best = (proposal, trial))
            end
        end
        if best !== nothing
            _count(stats, "m10_moves")
            return best
        end
    end
    solution, score
end

function macro_optimize(P, solution, candidates=nothing, deadline=nothing, stats=nothing; coordinate=true, strict=false, cache=nothing)
    score = evaluate(P, solution)
    coordinate = coordinate && !neutral(P)
    strict && (candidates = nothing)
    _expired(deadline) && return solution
    now = clock()
    share(fraction) = deadline === nothing ? nothing : now + fraction * max(0.0, deadline - now)
    solution, score = _boundary_search(P, solution, score, candidates, share(0.25), stats, coordinate)
    enabled = operators(P)
    enabled.relocation && ((solution, score) = _relocation_search(P, solution, score, candidates, share(0.5), stats, coordinate; cache=cache))
    enabled.scheduling && ((solution, score) = _ordered_search(P, solution, score, share(0.8), stats, coordinate, strict))
    knapsack_polish(P, solution, deadline, stats; strict=strict)
end

function _spatial_recreate(P, solution, candidates, rng, deadline; size=min(P.n, 12, max(2, floor(Int, sqrt(P.n)))))
    P.n < 2 && return solution
    seed = 1 + _randint(rng, P.n)
    ruined = sort(collect(1:P.n); by=node -> (dist(P, seed, node), node))[1:size]
    removed = Set(ruined)
    retained = [flight for flight in solution.sorties if isdisjoint(removed, flight)]
    retained_targets = Set(flight[2] for flight in retained)
    promote = Dict{Int,Vector{Int}}()
    for (_, target, land) in solution.sorties
        !(target in retained_targets) && !(target in removed) && push!(get!(promote, land, Int[]), target)
    end
    route = Int[]
    for node in solution.route
        append!(route, get(promote, node, Int[]))
        node in removed || push!(route, node)
    end
    pcg_shuffle!(rng, ruined)
    for (step, node) in enumerate(ruined)
        _expired(deadline) && return solution
        neighbors = _neighbors(candidates, node)
        gaps = [p for p in 1:length(route)-1 if neighbors === nothing || route[p] in neighbors || route[p+1] in neighbors]
        isempty(gaps) && (gaps = collect(1:length(route)-1))
        sort!(gaps; by=p -> (dist(P, route[p], node) + dist(P, node, route[p+1]) - dist(P, route[p], route[p+1]), p))
        at = step == 1 ? gaps[_randint(rng, min(3, length(gaps)))+1] : gaps[1]
        insert!(route, at + 1, node)
    end
    proposal = _with_route(solution, route; sorties=retained)
    try_evaluate(P, proposal) !== nothing ? proposal : solution
end

function _double_bridge(P, solution, rng, deadline)
    blocks = _ring_blocks(solution)
    (length(blocks) < 4 || _expired(deadline)) && return solution
    a, b, c, d = sort(_sample(rng, 1:length(blocks), 4))
    reordered = vcat(blocks[1:a], blocks[c+1:d], blocks[b+1:c], blocks[a+1:b], blocks[d+1:end])
    proposal = _blocks_solution(solution, reordered)
    try_evaluate(P, proposal) !== nothing ? proposal : solution
end

function _heavy_shift(P, solution, candidates, deadline)
    route = solution.route
    pickup_at = _pickup_positions(solution)
    anchors = Set(node for (launch, _, land) in solution.sorties for node in (launch, land))
    targets = Set(target for (_, target, _) in solution.sorties)
    early = [node for node in 1:P.n if pickup_at[node] < length(route) / 2 && (node in targets || !(node in anchors))]
    isempty(early) && return solution
    node = first(sort(early; by=item -> (-solution.z[item+1], -P.weights[item+1], pickup_at[item]), alg=MergeSort))
    flights = [flight for flight in solution.sorties if flight[2] != node]
    shortened = [item for item in route if item != node]
    neighbors = _neighbors(candidates, node)
    second_half = max(1, length(shortened) ÷ 2 + 1):length(shortened)-1
    gaps = [at for at in second_half if neighbors === nothing || shortened[at] in neighbors || shortened[at+1] in neighbors]
    isempty(gaps) && (gaps = collect(second_half))
    best, best_value = solution, -Inf
    for at in gaps
        _expired(deadline) && break
        proposal = _with_route(solution, vcat(shortened[1:at], node, shortened[at+1:end]); sorties=flights)
        trial = try_evaluate(P, proposal)
        trial !== nothing && trial.objective > best_value && ((best, best_value) = (proposal, trial.objective))
    end
    best
end

function perturb(P, solution, candidates, rng, kind, deadline=nothing)
    evaluate(P, solution)
    _expired(deadline) && return solution
    kind isa AbstractString && (kind = Dict("spatial" => 0, "ruin" => 0, "double_bridge" => 1, "heavy_shift" => 2)[kind])
    kind % 3 == 0 && return _spatial_recreate(P, solution, candidates, rng, deadline)
    kind % 3 == 1 && return _double_bridge(P, solution, rng, deadline)
    operators(P).heavy_shift ? _heavy_shift(P, solution, candidates, deadline) : solution
end

function _flipped_packing(P, solution, rng, flip_fraction)
    z = collect(solution.z)
    count = flip_fraction != 0 ? min(P.n, max(1, ceil(Int, flip_fraction * P.n))) : 0
    for node in _sample(rng, 1:P.n, count)
        z[node+1] = 1 - z[node+1]
    end
    neutral(P) && fill!(z, 0)
    load = sum((pickup(P, z, i) for i in 1:P.n); init=0.0)
    while load > P.W + EPS
        selected = [i for i in 1:P.n if z[i+1] != 0]
        node = selected[_randint(rng, length(selected))+1]
        z[node+1] = 0
        load -= P.weights[node+1]
    end
    z
end

function _route_restart(P, solution, rng, flip_fraction, deadline, stats)
    z = _flipped_packing(P, solution, rng, flip_fraction)
    size = min(P.n, max(2, ceil(Int, flip_fraction * P.n)))
    candidate = _spatial_recreate(P, Solution(solution.truck, (), z), nothing, rng, deadline; size=size)
    evaluate(P, candidate)
    _count(stats, "strong_restarts")
    _count(stats, "restart_bit_flips", sum(a != b for (a, b) in zip(solution.z, candidate.z)))
    _count(stats, "restart_ruined_customers", size)
    candidate
end

function strong_restart(P, solution, rng, flip_fraction=0.3, deadline=nothing; stats=nothing)
    evaluate(P, solution)
    (_expired(deadline) || P.n == 0) && return solution
    0 <= flip_fraction <= 1 || throw(ArgumentError("Restart flip fraction must be in [0, 1]"))
    operators(P).route_restart && return _route_restart(P, solution, rng, flip_fraction, deadline, stats)
    launches = Dict(launch => target for (launch, target, _) in solution.sorties)
    tour = Int[]
    for node in solution.route
        push!(tour, node)
        haskey(launches, node) && push!(tour, launches[node])
    end
    z = _flipped_packing(P, solution, rng, flip_fraction)
    prior = nothing
    reversals = 0
    for _ in 1:(P.n > 2 ? 2 : P.n == 2 ? 1 : 0)
        a, b = sort(_sample(rng, 1:P.n, 2))
        if prior == (a, b)
            pairs = [(i, j) for i in 1:P.n-1 for j in i+1:P.n if (i, j) != prior]
            a, b = pairs[_randint(rng, length(pairs))+1]
        end
        reverse!(tour, a + 1, b + 1)
        prior = (a, b)
        reversals += 1
    end
    candidate = split(P, tour, z)
    evaluate(P, candidate)
    _count(stats, "strong_restarts")
    _count(stats, "restart_dissolved_sorties", length(solution.sorties))
    _count(stats, "restart_bit_flips", sum(a != b for (a, b) in zip(solution.z, candidate.z)))
    _count(stats, "restart_two_opt_kicks", reversals)
    candidate
end
