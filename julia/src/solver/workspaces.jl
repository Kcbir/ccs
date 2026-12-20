mutable struct TruckWorkspace
    times::RowMatrix{Float64}
    parent::RowMatrix{Int}
    empty_parent::RowMatrix{Int}
    previous_available::Int
end
TruckWorkspace(rows, columns) = TruckWorkspace(rowundef(Float64, rows, columns), rowundef(Int, rows, columns), rowundef(Int, 0, 0), rows - 1)

@inline function reset_truck_times!(workspace::TruckWorkspace, blocked)
    available = workspace.previous_available
    subset = 0
    @inbounds while true
        workspace.times[subset+1, :] .= Inf
        subset == available && break
        subset = (subset - available) & available
    end
    workspace.previous_available = (size(workspace.times, 1) - 1) ⊻ blocked
    workspace.times
end

struct OrderedWorkspace
    truck_prefix::Vector{Float64}
    drone_prefix::Vector{Float64}
    arc_times::RowMatrix{Float64}
    best::RowMatrix{Float64}
    ahead::RowMatrix{Float64}
    parent_position::RowMatrix{Int}
    parent_count::RowMatrix{Int}
end
function OrderedWorkspace(count, len, traceback)
    dims = traceback ? (count + 1, len) : (0, 0)
    OrderedWorkspace(Vector{Float64}(undef, len), Vector{Float64}(undef, count + 1),
        rowundef(Float64, count + 1, len - 1), rowundef(Float64, count + 1, len), rowundef(Float64, count + 1, len),
        rowundef(Int, dims...), rowundef(Int, dims...))
end

struct ScreeningWorkspace
    pickups::Vector{Float64}
    ordered::Dict{Tuple{Int,Int,Bool},OrderedWorkspace}
end
ScreeningWorkspace(count) = ScreeningWorkspace(Vector{Float64}(undef, count), Dict{Tuple{Int,Int,Bool},OrderedWorkspace}())

ordered_workspace!(workspace::ScreeningWorkspace, count, len, traceback) =
    get!(() -> OrderedWorkspace(count, len, traceback), workspace.ordered, (count, len, traceback))

@inline function refill_pickups!(buffer, weights, z)
    @inbounds for i in eachindex(buffer, weights, z)
        buffer[i] = weights[i] * z[i]
    end
    buffer
end
