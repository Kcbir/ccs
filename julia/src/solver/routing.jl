function post_pack(P, route, deadline)
    best = Solution(route.truck, route.sorties, ntuple(_ -> 0, P.n + 2))
    best_value = evaluate(P, best).objective
    for alpha in (1.0, 0.5, 2.0)
        clock() >= deadline && break
        proposal = knapsack_polish(P, pack_iterative(P, route, alpha, deadline), deadline)
        score = evaluate(P, proposal).objective
        score > best_value + 1e-9 && ((best, best_value) = (proposal, score))
    end
    best
end

function farthest_insertion(P)
    route = [0, P.sink]
    remaining = Set(1:P.n)
    while !isempty(remaining)
        node = first(sort(collect(remaining); by=j -> (-minimum(dist(P, j, i) for i in route), j)))
        insertion_cost(p) = dist(P, route[p], node) + dist(P, node, route[p+1]) - dist(P, route[p], route[p+1])
        at = first(sort(collect(1:length(route)-1); by=p -> (insertion_cost(p), p)))
        insert!(route, at + 1, node)
        delete!(remaining, node)
    end
    route
end

function tour_moves(tour)
    moves = Vector{Int}[]
    L = length(tour)
    for i in 1:L-3, j in i+1:L-2
        push!(moves, vcat(tour[1:i], reverse(tour[i+1:j+1]), tour[j+2:end]))
        if j > i + 1
            swapped = copy(tour)
            swapped[i+1], swapped[j+1] = swapped[j+1], swapped[i+1]
            push!(moves, swapped)
        end
    end
    for i in 1:L-2
        rest = vcat(tour[1:i], tour[i+2:end])
        for j in 1:length(rest)-1
            candidate = vcat(rest[1:j], tour[i+1], rest[j+1:end])
            candidate != tour && push!(moves, candidate)
        end
    end
    moves
end

function ep_all(P, deadline)
    tour = farthest_insertion(P)
    z = zeros(Int, P.n + 2)
    cost(order) = first(_split_kernel(order, z, P.dist, P.weights, P.W, P.v_max, P.v_min, P.v_D, P.ED, P.WD))
    best_value = cost(tour)
    improved = true
    while improved && clock() < deadline
        improved = false
        for candidate in tour_moves(tour)
            clock() >= deadline && break
            trial = cost(candidate)
            if trial < best_value - 1e-9
                tour, best_value = candidate, trial
                improved = true
                break
            end
        end
    end
    split(P, tour, Tuple(z))
end

function grouped_windows(rings, max_nodes=20)
    result = Tuple[]
    previous_end = -1
    for left in 0:length(rings)-1
        customers = Int[]
        right = left
        while right < length(rings)
            ring = rings[right+1]
            proposed = vcat(customers, collect(ring.customers))
            length(proposed) + 2 > max_nodes && right > left && break
            customers = proposed
            right += 1
            if right < length(rings)
                length(customers) + 3 > max_nodes && break
                push!(customers, ring.end)
            end
        end
        (right == left || right == previous_end) && continue
        previous_end = right
        endpoint = rings[right].end
        !isempty(customers) && customers[end] == endpoint && pop!(customers)
        push!(result, (left, right, Tuple(customers)))
    end
    result
end

function optimize_routing(proxy, current, deadline, stats)
    cache = Dict{Any,Any}()
    while clock() < deadline
        rings = rings_from_solution(proxy, current)
        score = evaluate(proxy, current)
        pos = _positions(current)
        best, gain = nothing, 1e-9
        for (left, right, customers) in grouped_windows(rings)
            clock() >= deadline && return current
            start, endpoint = rings[left+1].start, rings[right].end
            key = (start, endpoint, Tuple(sort(collect(customers))))
            if !haskey(cache, key)
                nodes = (start, sort(collect(customers))..., endpoint)
                indices = collect(nodes) .+ 1
                count = length(nodes) - 2
                window = Problem(count, proxy.coords[indices, :], proxy.dist[indices, indices], zeros(count + 2), zeros(count + 2),
                                 proxy.W, proxy.v_max, proxy.v_max, proxy.v_D, 1.0, proxy.ED, proxy.WD)
                result = ep_all(window, deadline)
                replacement = [Ring(Tuple(nodes[i+1] for i in r.truck), r.target < 0 ? -1 : nodes[r.target+1])
                               for r in rings_from_solution(window, result)]
                cache[key] = (replacement, evaluate(window, result).time)
                stats["chainlet_calls"] += 1
            end
            replacement, duration = cache[key]
            delta = score.tau_dep[pos[endpoint]+1] - score.tau_dep[pos[start]+1] - duration
            delta > gain && ((gain, best) = (delta, (left, right, replacement)))
        end
        if best === nothing
            stats["routing_converged"] = true
            break
        end
        left, right, replacement = best
        proposal = solution_from_rings(vcat(rings[1:left], replacement, rings[right+1:end]), current.z)
        evaluate(proxy, proposal).time < score.time - 1e-9 || error("Vanilla ICP chainlet delta disagrees with full routing cost")
        current = proposal
        stats["chainlet_moves"] += 1
    end
    current
end
