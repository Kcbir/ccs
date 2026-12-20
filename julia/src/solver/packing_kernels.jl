function _profit_and_mass(profits, weights, z)
    profit = mass = 0.0
    @inbounds for v in eachindex(z)
        profit += profits[v] * z[v]
        mass += weights[v] * z[v]
    end
    profit, mass
end

_drone_overloaded(land_target, weights, z, WD) = any(k -> k >= 0 && weights[k+1] * z[k+1] > WD + 1e-9, land_target)

function _schedule_clock!(departure, route, land_target, land_launch, dist, weights, z, vmax, slope, vd)
    clock = load = 0.0
    @inbounds for j in 1:length(route)
        v, k = route[j], land_target[j]
        if k >= 0
            launch = land_launch[j] + 1
            clock = max(clock, departure[launch] + (dist[route[launch]+1, k+1] + dist[k+1, v+1]) / vd)
            load += weights[k+1] * z[k+1]
        end
        load += weights[v+1] * z[v+1]
        departure[j] = clock
        j < length(route) && (clock += dist[v+1, route[j+1]+1] / (vmax - slope * load))
    end
    clock
end

function _fixed_schedule_value(route, land_target, land_launch, dist, weights, profits, W, vmax, slope, vd, WD, R, z)
    profit, mass = _profit_and_mass(profits, weights, z)
    (mass > W + 1e-9 || _drone_overloaded(land_target, weights, z, WD)) && return -Inf
    profit - R * _schedule_clock!(zeros(length(route)), route, land_target, land_launch, dist, weights, z, vmax, slope, vd)
end

function _packing_kernel(route, land_target, land_launch, dist, weights, profits, W, vmax, slope, vd, WD, R, base_z, nodes)
    z = copy(base_z)
    best, best_z = -Inf, copy(base_z)
    departure = zeros(length(route))
    for mask in 0:(1 << length(nodes))-1
        for (j, node) in enumerate(nodes)
            z[node+1] = (mask >> (j - 1)) & 1
        end
        profit, mass = _profit_and_mass(profits, weights, z)
        (mass > W + 1e-9 || _drone_overloaded(land_target, weights, z, WD)) && continue
        value = profit - R * _schedule_clock!(departure, route, land_target, land_launch, dist, weights, z, vmax, slope, vd)
        value > best && ((best, best_z) = (value, copy(z)))
    end
    best, best_z
end
