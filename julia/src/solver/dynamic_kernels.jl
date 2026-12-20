function _subset_masses(pickups)
    masses = zeros(1 << length(pickups))
    @inbounds for mask in 1:(1 << length(pickups)) - 1
        node = trailing_zeros(mask)
        masses[mask+1] = masses[(mask ⊻ (1 << node))+1] + pickups[node+1]
    end
    masses
end

function _truck_paths(dist, masses, blocked, launch, entering_load, vmax, slope, traceback=true, workspace=nothing)
    n = size(dist, 1) - 2
    nstates = 1 << n
    times = workspace === nothing ? cfill(Inf, nstates, n + 1) : reset_truck_times!(workspace, blocked)
    parent = workspace === nothing ? cfill(-1, traceback ? (nstates, n + 1) : (0, 0)) :
             traceback ? fill!(workspace.parent, -1) : workspace.empty_parent
    times[1, n+1] = 0.0
    available = (nstates - 1) ⊻ blocked
    subset = 0
    @inbounds while true
        speed = vmax - slope * (entering_load + masses[blocked+1] + masses[subset+1])
        for last in BitNodes(subset == 0 ? 1 << n : subset)
            old = times[subset+1, last+1]
            isfinite(old) || continue
            current = last == n ? launch : last
            for node in BitNodes(available ⊻ subset)
                bit = 1 << node
                (blocked | subset) & bit != 0 && continue
                next = subset | bit
                trial = old + dist[current+1, node+1] / speed
                if trial < times[next+1, node+1]
                    times[next+1, node+1] = trial
                    traceback && (parent[next+1, node+1] = last)
                end
            end
        end
        subset == available && break
        subset = (subset - available) & available
    end
    times, parent
end

function _chainlet_kernel(dist, pickups, entering_load, vmax, slope, vd, endurance, drone_capacity, max_sorties)
    n = length(pickups)
    full = (1 << n) - 1
    origin, terminal = n, n + 1
    masses = _subset_masses(pickups)
    workspace = TruckWorkspace(1 << n, n + 1)
    best = cfill(Inf, 1 << n, n + 2, max_sorties + 1)
    previous_mask = cfill(-1, size(best)...)
    previous_last = cfill(-1, size(best)...)
    previous_sorties = cfill(-1, size(best)...)
    previous_target = cfill(-1, size(best)...)
    best[1, origin+1, 1] = 0.0
    @inbounds for mask in 0:full, last in BitNodes(mask == 0 ? 1 << n : mask)
        any(isfinite(best[mask+1, last+1, used+1]) for used in 0:max_sorties) || continue
        speed = vmax - slope * (entering_load + masses[mask+1])
        for used in 0:max_sorties
            current = best[mask+1, last+1, used+1]
            isfinite(current) || continue
            for node in BitNodes(mask == full ? 1 << n : full ⊻ mask)
                if node == n
                    mask == full || continue
                    endpoint, next = terminal, mask
                else
                    mask & (1 << node) != 0 && continue
                    endpoint, next = node, mask | (1 << node)
                end
                trial = current + dist[last+1, endpoint+1] / speed
                if trial < best[next+1, endpoint+1, used+1]
                    best[next+1, endpoint+1, used+1] = trial
                    previous_mask[next+1, endpoint+1, used+1] = mask
                    previous_last[next+1, endpoint+1, used+1] = last
                    previous_sorties[next+1, endpoint+1, used+1] = used
                    previous_target[next+1, endpoint+1, used+1] = -1
                end
            end
        end
        (mask == full || max_sorties == 0 || vd <= 0) && continue
        any(isfinite(best[mask+1, last+1, used+1]) for used in 0:max_sorties-1) || continue
        paths, _ = _truck_paths(dist, masses, mask, last, entering_load, vmax, slope, false, workspace)
        available = full ⊻ mask
        subset = 0
        while true
            for endpoint in BitNodes(subset | (1 << n))
                if endpoint == n
                    actual_end = terminal
                    end_speed = vmax - slope * (entering_load + masses[mask+1] + masses[subset+1])
                    if subset == 0
                        path_time = dist[last+1, terminal+1] / end_speed
                    else
                        path_time = Inf
                        for tail in BitNodes(subset)
                            trial = paths[subset+1, tail+1] + dist[tail+1, terminal+1] / end_speed
                            trial < path_time && (path_time = trial)
                        end
                    end
                else
                    actual_end = endpoint
                    path_time = paths[subset+1, endpoint+1]
                end
                isfinite(path_time) || continue
                for target in BitNodes(full ⊻ (mask | subset))
                    bit = 1 << target
                    ((mask | subset) & bit != 0 || pickups[target+1] > drone_capacity + 1e-9) && continue
                    next = mask | subset | bit
                    actual_end == terminal && next != full && continue
                    distance = dist[last+1, target+1] + dist[target+1, actual_end+1]
                    distance > endurance + 1e-9 && continue
                    duration = max(path_time, distance / vd)
                    for used in 0:max_sorties-1
                        trial = best[mask+1, last+1, used+1] + duration
                        if trial < best[next+1, actual_end+1, used+2]
                            best[next+1, actual_end+1, used+2] = trial
                            previous_mask[next+1, actual_end+1, used+2] = mask
                            previous_last[next+1, actual_end+1, used+2] = last
                            previous_sorties[next+1, actual_end+1, used+2] = used
                            previous_target[next+1, actual_end+1, used+2] = target
                        end
                    end
                end
            end
            subset == available && break
            subset = (subset - available) & available
        end
    end

    used = 0
    for count in 1:max_sorties
        best[full+1, terminal+1, count+1] < best[full+1, terminal+1, used+1] && (used = count)
    end
    optimum = best[full+1, terminal+1, used+1]
    ring_paths = cfill(-1, n + 1, n + 2)
    ring_lengths = zeros(Int, n + 1)
    ring_targets = fill(-1, n + 1)
    count = 0
    mask, last = full, terminal
    @inbounds while last != origin
        before = previous_mask[mask+1, last+1, used+1]
        launch = previous_last[mask+1, last+1, used+1]
        old_used = previous_sorties[mask+1, last+1, used+1]
        target = previous_target[mask+1, last+1, used+1]
        before < 0 && return Inf, ring_paths, ring_lengths, ring_targets, 0
        if target < 0
            ring_paths[count+1, 1] = launch
            ring_paths[count+1, 2] = last
            ring_lengths[count+1] = 2
        else
            subset = mask ⊻ before ⊻ (1 << target)
            paths, parent = _truck_paths(dist, masses, before, launch, entering_load, vmax, slope, true, workspace)
            backwards = fill(-1, n + 2)
            steps = 0
            tail = last
            if last == terminal
                backwards[steps+=1] = terminal
                if subset == 0
                    tail = n
                else
                    end_speed = vmax - slope * (entering_load + masses[before+1] + masses[subset+1])
                    value = Inf
                    for candidate in BitNodes(subset)
                        trial = paths[subset+1, candidate+1] + dist[candidate+1, terminal+1] / end_speed
                        trial < value && ((value, tail) = (trial, candidate))
                    end
                end
            end
            remaining = subset
            while remaining != 0
                backwards[steps+=1] = tail
                predecessor = parent[remaining+1, tail+1]
                remaining ⊻= 1 << tail
                tail = predecessor
            end
            backwards[steps+=1] = launch
            for i in 1:steps
                ring_paths[count+1, i] = backwards[steps-i+1]
            end
            ring_lengths[count+1] = steps
            ring_targets[count+1] = target
        end
        count += 1
        mask, last, used = before, launch, old_used
    end
    optimum, ring_paths, ring_lengths, ring_targets, count
end

function _ordered_kernel(dist, route, targets, pickups, vmax, slope, vd, endurance, drone_capacity, traceback=true, workspace=nothing, cutoff=Inf)
    len, count = length(route), length(targets)
    truck_prefix = workspace === nothing ? zeros(len) : fill!(workspace.truck_prefix, 0.0)
    drone_prefix = workspace === nothing ? zeros(count + 1) : fill!(workspace.drone_prefix, 0.0)
    @inbounds for p in 1:len
        truck_prefix[p] = pickups[route[p]+1]
        p > 1 && (truck_prefix[p] += truck_prefix[p-1])
    end
    @inbounds for s in 1:count
        drone_prefix[s+1] = drone_prefix[s] + pickups[targets[s]+1]
    end
    arc_times = workspace === nothing ? rowundef(Float64, count + 1, len - 1) : workspace.arc_times
    @inbounds for served in 0:count, p in served:min(len - 1, len - count + served) - 1
        speed = vmax - slope * (truck_prefix[p+1] + drone_prefix[served+1])
        arc_times[served+1, p+1] = dist[route[p+1]+1, route[p+2]+1] / speed
    end
    bounded = isfinite(cutoff) && (len - count)^2 > 8 * len
    limit = cutoff * (1 + 1e-12) + 1e-9
    ahead = !bounded ? nothing : workspace === nothing ? rowundef(Float64, count + 1, len) : workspace.ahead
    if bounded
        @inbounds for served in 0:count
            left = 0.0
            ahead[served+1, len] = 0.0
            for p in len-2:-1:0
                left += dist[route[p+1]+1, route[p+2]+1] / (vmax - slope * (truck_prefix[p+1] + drone_prefix[served+1]))
                ahead[served+1, p+1] = left
            end
        end
    end
    best = workspace === nothing ? cfill(Inf, count + 1, len) : fill!(workspace.best, Inf)
    shape = traceback ? (count + 1, len) : (0, 0)
    parent_position = workspace === nothing ? cfill(-1, shape) : fill!(workspace.parent_position, -1)
    parent_count = workspace === nothing ? cfill(-1, shape) : fill!(workspace.parent_count, -1)
    best[1, 1] = 0.0
    @inbounds for launch in 0:len-2, served in 0:count
        remaining = count - served
        arcs = len - 1 - launch
        remaining > arcs && continue
        current = best[served+1, launch+1]
        isfinite(current) || continue
        bounded && current + ahead[served+1, launch+1] > limit && continue
        trial = current + arc_times[served+1, launch+1]
        if remaining < arcs && trial < best[served+1, launch+2]
            best[served+1, launch+2] = trial
            if traceback
                parent_position[served+1, launch+2] = launch
                parent_count[served+1, launch+2] = served
            end
        end
        served == count && continue
        target = targets[served+1]
        pickups[target+1] > drone_capacity + 1e-9 && continue
        truck_time = 0.0
        for land in launch+1:len-remaining
            truck_time += arc_times[served+1, land]
            distance = dist[route[launch+1]+1, target+1] + dist[target+1, route[land+1]+1]
            distance > endurance + 1e-9 && continue
            trial = current + max(truck_time, distance / vd)
            if trial < best[served+2, land+1]
                best[served+2, land+1] = trial
                if traceback
                    parent_position[served+2, land+1] = launch
                    parent_count[served+2, land+1] = served
                end
            end
        end
    end
    best[count+1, len], parent_position, parent_count
end
