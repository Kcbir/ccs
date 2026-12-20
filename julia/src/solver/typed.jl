include("typed_kernels.jl")

const TYPED_KINDS = ("truck_insert", "truck_swap", "truck_reverse", "drone_insert", "drone_swap", "drone_reverse",
                     "promotion", "role_swap", "demotion")

function typed_moves(trucks, drones)
    moves = NTuple{3,Int}[]
    for (role, count) in enumerate((trucks, drones)), i in 1:count
        kind = 3 * (role - 1)
        for j in 1:count
            j == i || push!(moves, (kind + 1, i, j))
        end
        for j in i+1:count
            push!(moves, (kind + 2, i, j))
            j > i + 1 && push!(moves, (kind + 3, i, j))
        end
    end
    for i in 1:trucks
        if drones + 1 <= trucks
            for j in 1:drones+1
                push!(moves, (7, i, j))
            end
        end
        for j in 1:drones
            push!(moves, (8, i, j))
        end
    end
    for i in 1:drones, j in 1:trucks+1
        push!(moves, (9, i, j))
    end
    moves
end

@inline function _put!(out, at, source, from, to)
    @inbounds for k in from:to
        out[at] = source[k]
        at += 1
    end
    at
end
@inline _put!(out, at, node::Int) = (@inbounds out[at] = node; at + 1)

@inline function _write_moved!(out, at, order, i, j)
    if j < i
        at = _put!(out, _put!(out, _put!(out, at, order, 1, j - 1), order[i]), order, j, i - 1)
        _put!(out, at, order, i + 1, length(order))
    else
        at = _put!(out, _put!(out, _put!(out, at, order, 1, i - 1), order, i + 1, j), order[i])
        _put!(out, at, order, j + 1, length(order))
    end
end
@inline function _write_swapped!(out, at, order, i, j)
    stop = _put!(out, at, order, 1, length(order))
    @inbounds out[at+i-1], out[at+j-1] = order[j], order[i]
    stop
end
@inline function _write_reversed!(out, at, order, i, j)
    at = _put!(out, at, order, 1, i - 1)
    @inbounds for k in j:-1:i
        out[at] = order[k]
        at += 1
    end
    _put!(out, at, order, j + 1, length(order))
end
@inline _write_without!(out, at, order, i) = _put!(out, _put!(out, at, order, 1, i - 1), order, i + 1, length(order))
@inline _write_with!(out, at, order, j, node) = _put!(out, _put!(out, _put!(out, at, order, 1, j - 1), node), order, j, length(order))
@inline function _write_replaced!(out, at, order, i, node)
    stop = _put!(out, at, order, 1, length(order))
    @inbounds out[at+i-1] = node
    stop
end

function write_typed_move!(route, target, truck, drone, sink, kind, i, j)
    @inbounds route[1] = 0
    a = b = 0
    if kind <= 3
        a, b = kind == 3 ? (0, 0) : kind == 2 ? (truck[i], truck[j]) : (truck[i], 0)
        stop = kind == 1 ? _write_moved!(route, 2, truck, i, j) : kind == 2 ? _write_swapped!(route, 2, truck, i, j) : _write_reversed!(route, 2, truck, i, j)
        count = _put!(target, 1, drone, 1, length(drone)) - 1
    elseif kind <= 6
        a, b = kind == 6 ? (0, 0) : kind == 5 ? (drone[i], drone[j]) : (drone[i], 0)
        stop = _put!(route, 2, truck, 1, length(truck))
        count = (kind == 4 ? _write_moved!(target, 1, drone, i, j) : kind == 5 ? _write_swapped!(target, 1, drone, i, j) : _write_reversed!(target, 1, drone, i, j)) - 1
    elseif kind == 7
        a = truck[i]
        stop = _write_without!(route, 2, truck, i)
        count = _write_with!(target, 1, drone, j, a) - 1
    elseif kind == 8
        a, b = truck[i], drone[j]
        stop = _write_replaced!(route, 2, truck, i, b)
        count = _write_replaced!(target, 1, drone, j, a) - 1
    else
        a = drone[i]
        stop = _write_with!(route, 2, truck, j, a)
        count = _write_without!(target, 1, drone, i) - 1
    end
    @inbounds route[stop] = sink
    stop, count, a, b
end

@inline function _mix(h::UInt64, x::Int)
    h = (h ⊻ (x % UInt64)) * 0x9e3779b97f4a7c15
    h ⊻ (h >> 29)
end

@inline function _flip_variants(a, b)
    none = (0, 0)
    a == 0 && return 1, (none, none, none, none)
    b == 0 && return 2, (none, (a, 0), none, none)
    4, (none, (a, 0), (b, 0), minmax(a, b))
end

function typed_rows(truck::Vector{Int}, drone::Vector{Int}, n)
    moves = typed_moves(length(truck), length(drone))
    rows = length(moves) + 1
    routes = rowundef(Int, rows, n + 2)
    targets = rowundef(Int, rows, max(1, n))
    lengths = rowundef(Int, rows, 2)
    moved = rowzeros(Int, rows, 2)
    hashes = Vector{UInt64}(undef, rows)
    route_columns, target_columns = parent(routes), parent(targets)
    sink = n + 1
    @inbounds for row in 1:rows
        route, target = view(route_columns, :, row), view(target_columns, :, row)
        if row == 1
            stop = _put!(route, _put!(route, _put!(route, 1, 0), truck, 1, length(truck)), sink) - 1
            count, a, b = _put!(target, 1, drone, 1, length(drone)) - 1, 0, 0
        else
            stop, count, a, b = write_typed_move!(route, target, truck, drone, sink, moves[row-1]...)
        end
        lengths[row, 1], lengths[row, 2], moved[row, 1], moved[row, 2] = stop, count, a, b
        h = _mix(UInt64(stop), count)
        for k in 1:stop
            h = _mix(h, route[k])
        end
        for k in 1:count
            h = _mix(h, target[k])
        end
        hashes[row] = h
    end

    masks = zeros(UInt8, rows)
    first_rows = Dict{UInt64,Vector{Int}}()
    listed = Dict{Int,Set{NTuple{2,Int}}}()
    duplicates = 0
    @inbounds for row in 2:rows
        count, variants = _flip_variants(moved[row, 1], moved[row, 2])
        same = get!(() -> Int[], first_rows, hashes[row])
        first = 0
        for earlier in same
            if lengths[earlier, 1] == lengths[row, 1] && lengths[earlier, 2] == lengths[row, 2] &&
               _same(route_columns, earlier, row, lengths[row, 1]) && _same(target_columns, earlier, row, lengths[row, 2])
                first = earlier
                break
            end
        end
        if first == 0
            push!(same, row)
            masks[row] = UInt8((1 << count) - 1)
            continue
        end
        flips = get!(listed, first) do
            known, own = _flip_variants(moved[first, 1], moved[first, 2])
            Set{NTuple{2,Int}}(own[v] for v in 1:known)
        end
        for v in 1:count
            if variants[v] in flips
                duplicates += 1
            else
                push!(flips, variants[v])
                masks[row] |= UInt8(1 << (v - 1))
            end
        end
    end
    routes, targets, lengths, moved, masks, moves, duplicates
end

@inline function _same(columns, a, b, count)
    @inbounds for k in 1:count
        columns[k, a] == columns[k, b] || return false
    end
    true
end

function typed_step(P, solution, stats=nothing)
    score = evaluate(P, solution)
    truck, drone = collect.(Int, sequences(solution))
    routes, targets, lengths, moved, masks, moves, duplicates = typed_rows(truck, drone, P.n)
    best_value, row, a, b, calls, pruned = screen(P.dist, P.weights, P.profits, P.W, P.v_max, speed_slope(P), P.v_D, P.ED, P.WD, P.R,
        Int[solution.z...], score.objective, score.profit, routes, targets, lengths, moved, masks)
    for (key, amount) in (("typed_sweeps", 1), ("typed_dp_calls", calls), ("typed_bound_prunes", pruned), ("typed_duplicates_skipped", duplicates))
        _count(stats, key, Int(amount))
    end
    row < 0 && return solution

    t, d = routes[row+1, 2:lengths[row+1, 1]-1], targets[row+1, 1:lengths[row+1, 2]]
    kind = row == 0 ? "anchors" : TYPED_KINDS[moves[row][1]]
    z = collect(solution.z)
    for node in (a, b)
        node != 0 && (z[node+1] = 1 - z[node+1])
    end
    result = schedule_ordered(P, t, d, Tuple(z))
    (result === nothing || !isapprox(evaluate(P, result).objective, best_value; rtol=1e-10, atol=1e-7)) &&
        error("Compiled typed screening disagrees with physical replay")
    if row == 0
        kind = b != 0 ? "packing_pair" : a != 0 ? "packing_single" : "anchors"
    elseif a != 0 || b != 0
        kind *= "_packing"
    end
    _count(stats, "typed_" * kind * "_moves")
    result
end
