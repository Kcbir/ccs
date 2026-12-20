function _prefix_kernel(route, z, dist, weights, vmax, slope, vd, land, landing_launch, W_dep, tau_arr, tau_dep, start)
    load = start > 0 ? W_dep[start] : 0.0
    @inbounds for p in start+1:length(route)
        node, now, target = route[p], tau_arr[p], land[p]
        if target >= 0
            launch = landing_launch[p] + 1
            now = max(now, tau_dep[launch] + (dist[route[launch]+1, target+1] + dist[target+1, node+1]) / vd)
            load += weights[target+1] * z[target+1]
        end
        load += weights[node+1] * z[node+1]
        W_dep[p] = load
        tau_dep[p] = now
        p < length(route) && (tau_arr[p+1] = now + dist[node+1, route[p+1]+1] / (vmax - slope * load))
    end
end
