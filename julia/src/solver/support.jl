using OrderedCollections: OrderedDict
using SHA
using LinearAlgebra: Transpose

const EPS = 1e-9
tolerance(objective) = 1e-7 * max(1.0, abs(objective) / 1e7)

const RowMatrix{T} = Transpose{T,Matrix{T}}
rowundef(::Type{T}, rows, columns) where T = transpose(Matrix{T}(undef, columns, rows))
rowzeros(::Type{T}, rows, columns) where T = transpose(zeros(T, columns, rows))
function cfill(value, dims::Vararg{Int,N}) where N
    N <= 1 && return fill(value, dims...)
    N == 2 && return transpose(fill(value, reverse(dims)...))
    PermutedDimsArray(fill(value, reverse(dims)...), ntuple(i -> N - i + 1, N))
end
cfill(value, dims::Tuple) = cfill(value, dims...)

struct BitNodes
    mask::Int
end
Base.eltype(::Type{BitNodes}) = Int
Base.IteratorSize(::Type{BitNodes}) = Base.SizeUnknown()
@inline Base.iterate(nodes::BitNodes, state=nodes.mask) = state == 0 ? nothing : (trailing_zeros(state), state & (state - 1))

dist(P, a, b) = P.dist[a+1, b+1]
pickup(P, z, node) = P.weights[node+1] * z[node+1]
speed_slope(P) = (P.v_max - P.v_min) / P.W
neutral(P) = !any(!iszero, P.weights) && !any(!iszero, P.profits)

dotsum(a, b) = sum(a[i] * b[i] for i in eachindex(a, b))
isclose(a, b; rtol=1e-9, atol=1e-8) = abs(a - b) <= atol + rtol * abs(b)
clock() = time_ns() * 1e-9
_expired(deadline) = deadline !== nothing && clock() >= deadline

function _count(stats, key, amount=1)
    stats === nothing || (stats[key] = get(stats, key, 0) + amount)
    nothing
end

touch!(cache, key) = (value = pop!(cache, key); cache[key] = value)
function cacheput!(cache, key, value, limit=4096)
    !haskey(cache, key) && length(cache) >= limit && popfirst!(cache)
    cache[key] = value
end

function combinations(values, k)
    result = Tuple[]
    function visit(prefix, start, left)
        left == 0 && return push!(result, Tuple(prefix))
        for i in start:length(values)-left+1
            push!(prefix, values[i])
            visit(prefix, i + 1, left - 1)
            pop!(prefix)
        end
    end
    k >= 0 && visit(Int[], 1, k)
    result
end
