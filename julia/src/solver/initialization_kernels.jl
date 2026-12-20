function _split_kernel(tour, z, dist, weights, W, vmax, vmin, vd, ED, WD)
    m = length(tour)
    slope = (vmax - vmin) / W
    node(i) = tour[i+1] + 1
    prefix_w = zeros(m)
    base_time = zeros(m)
    @inbounds for i in 0:m-1
        prefix_w[i+1] = (i > 0 ? prefix_w[i] : 0.0) + weights[node(i)] * z[node(i)]
        i > 0 && (base_time[i+1] = base_time[i] + dist[node(i - 1), node(i)] / (vmax - slope * prefix_w[i]))
    end
    best, parent, target = fill(Inf, m), fill(-1, m), fill(-1, m)
    best[1] = 0.0
    @inbounds for i in 0:m-2
        direct = best[i+1] + base_time[i+2] - base_time[i+1]
        direct < best[i+2] && ((best[i+2], parent[i+2], target[i+2]) = (direct, i, -1))
        vd == 0 && continue
        for k in i+1:m-2
            kw = weights[node(k)] * z[node(k)]
            (kw > WD + 1e-9 || dist[node(i), node(k)] > ED + 1e-9) && continue
            truck_time = base_time[k] - base_time[i+1]
            previous = k - 1
            for j in k+1:m-1
                load = prefix_w[previous+1] - (previous > k ? kw : 0.0)
                truck_time += dist[node(previous), node(j)] / (vmax - slope * load)
                previous = j
                flight = dist[node(i), node(k)] + dist[node(k), node(j)]
                if flight <= ED + 1e-9
                    candidate = best[i+1] + max(truck_time, flight / vd)
                    candidate < best[j+1] && ((best[j+1], parent[j+1], target[j+1]) = (candidate, i, k))
                end
            end
        end
    end
    best[m], parent, target
end
