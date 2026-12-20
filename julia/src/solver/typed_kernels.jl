function truck_lower_bound(dist, route, pickups, vmax, slope, targets=nothing)
    len = length(route)
    count = targets === nothing ? 0 : length(targets)
    count > len - 1 && return Inf
    elapsed = truck_load = drone_load = 0.0
    @inbounds for i in 0:len-2
        truck_load += pickups[route[i+1]+1]
        targets !== nothing && i >= len - count && (drone_load += pickups[targets[i-(len-count)+1]+1])
        elapsed += dist[route[i+1]+1, route[i+2]+1] / (vmax - slope * (truck_load + drone_load))
    end
    elapsed
end

function _consider(dist, weights, profits, W, vmax, slope, vd, ED, WD, R, route, targets, base_z, base_mass, base_profit,
                   first, second, incumbent, workspace=nothing)
    pickups = workspace === nothing ? weights .* base_z : refill_pickups!(workspace.pickups, weights, base_z)
    mass, profit = base_mass, base_profit
    @inbounds for v in (first, second)
        v == 0 && continue
        delta = 1 - 2 * base_z[v+1]
        pickups[v+1] += delta * weights[v+1]
        mass += delta * weights[v+1]
        profit += delta * profits[v+1]
    end
    (mass > W + EPS || (!isempty(targets) && vd <= 0)) && return -Inf, 0, 0
    any(v -> pickups[v+1] > WD + EPS, targets) && return -Inf, 0, 0
    bound = truck_lower_bound(dist, route, pickups, vmax, slope, targets)
    profit - R * bound < incumbent - 1e-7 && return -Inf, 0, 1
    ordered = workspace === nothing ? nothing : ordered_workspace!(workspace, length(targets), length(route), false)
    cutoff = R > 0 ? (profit - incumbent + 1e-7) / R : Inf
    duration, _, _ = _ordered_kernel(dist, route, targets, pickups, vmax, slope, vd, ED, WD, false, ordered, cutoff)
    duration > cutoff && return -Inf, 1, 0
    profit - R * duration, 1, 0
end

function screen(dist, weights, profits, W, vmax, slope, vd, ED, WD, R, z, objective, profit, routes, targets, lengths, moved, masks)
    workspace = ScreeningWorkspace(length(z))
    neutral = !any(!iszero, weights) && !any(!iszero, profits)
    mass = dotsum(weights, Float64.(z))
    best, winner, first, second = objective, -1, 0, 0
    calls = pruned = 0
    flips = [(0, 0)]
    if !neutral
        for i in 1:length(z)-2
            push!(flips, (i, 0))
            append!(flips, (i, j) for j in i+1:length(z)-2)
        end
    end
    route = view(routes, 1, 1:lengths[1, 1])
    drone = view(targets, 1, 1:lengths[1, 2])
    for (a, b) in flips
        value, c, p = _consider(dist, weights, profits, W, vmax, slope, vd, ED, WD, R, route, drone, z, mass, profit, a, b, best, workspace)
        calls += c
        pruned += p
        value > best + EPS && ((best, winner, first, second) = (value, 0, a, b))
    end
    @inbounds for row in 1:size(routes, 1)-1
        route = view(routes, row + 1, 1:lengths[row+1, 1])
        drone = view(targets, row + 1, 1:lengths[row+1, 2])
        for variant in 0:(neutral ? 0 : 3)
            masks[row+1] & (1 << variant) == 0 && continue
            a = variant & 1 != 0 ? moved[row+1, 1] : 0
            b = variant & 2 != 0 ? moved[row+1, 2] : 0
            value, c, p = _consider(dist, weights, profits, W, vmax, slope, vd, ED, WD, R, route, drone, z, mass, profit, a, b, best, workspace)
            calls += c
            pruned += p
            value > best + EPS && ((best, winner, first, second) = (value, row, a, b))
        end
    end
    best, winner, first, second, calls, pruned
end
