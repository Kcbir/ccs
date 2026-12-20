mutable struct PCG64
    state::UInt128
    inc::UInt128
    has_uint32::Bool
    uinteger::UInt32
end
const PCG_MULT = (UInt128(2549297995355413924) << 64) | UInt128(4865540595714422341)

function seed_words(seed::Integer)
    seed >= 0 || throw(ArgumentError("expected non-negative seed"))
    entropy = UInt32[]
    s = UInt128(seed)
    s == 0 && push!(entropy, 0)
    while s > 0
        push!(entropy, UInt32(s & 0xffffffff))
        s >>= 32
    end
    pool = zeros(UInt32, 4)
    hash_const = UInt32(0x43b0d7e5)
    function hashmix(v)
        v ⊻= hash_const
        hash_const *= 0x931e8875
        v *= hash_const
        v ⊻ (v >> 16)
    end
    mix(x, y) = let r = 0xca01f9dd * x - 0x4973f715 * y
        r ⊻ (r >> 16)
    end
    for i in 1:4
        pool[i] = hashmix(i <= length(entropy) ? entropy[i] : UInt32(0))
    end
    for src in 1:4, dst in 1:4
        src != dst && (pool[dst] = mix(pool[dst], hashmix(pool[src])))
    end
    for src in 5:length(entropy), dst in 1:4
        pool[dst] = mix(pool[dst], hashmix(entropy[src]))
    end
    words = zeros(UInt32, 8)
    hc = UInt32(0x8b51f9dd)
    for i in 1:8
        v = pool[mod1(i, 4)] ⊻ hc
        hc *= 0x58f38ded
        v *= hc
        words[i] = v ⊻ (v >> 16)
    end
    [UInt64(words[2i-1]) | (UInt64(words[2i]) << 32) for i in 1:4]
end

function PCG64(seed::Integer)
    words = seed_words(seed)
    initial = (UInt128(words[1]) << 64) | words[2]
    inc = ((UInt128(words[3]) << 64) | words[4]) << 1 | UInt128(1)
    PCG64((inc + initial) * PCG_MULT + inc, inc, false, 0)
end

function next64!(rng::PCG64)
    rng.state = rng.state * PCG_MULT + rng.inc
    x = UInt64((rng.state >> 64) ⊻ (rng.state & typemax(UInt64)))
    rot = Int(rng.state >> 122)
    (x >> rot) | (x << ((-rot) & 63))
end

function next32!(rng::PCG64)
    if rng.has_uint32
        rng.has_uint32 = false
        return rng.uinteger
    end
    v = next64!(rng)
    rng.has_uint32 = true
    rng.uinteger = UInt32(v >> 32)
    UInt32(v & 0xffffffff)
end

function bounded!(rng::PCG64, max_inclusive::Integer)
    max_inclusive >= 0 || throw(ArgumentError("empty random range"))
    max_inclusive == 0 && return 0
    max_inclusive < typemax(UInt32) || throw(ArgumentError("Solver bounds must fit UInt32"))
    span = UInt32(max_inclusive + 1)
    m = UInt64(next32!(rng)) * span
    lo = UInt32(m & 0xffffffff)
    if lo < span
        threshold = (typemax(UInt32) - UInt32(max_inclusive)) % span
        while lo < threshold
            m = UInt64(next32!(rng)) * span
            lo = UInt32(m & 0xffffffff)
        end
    end
    Int(m >> 32)
end
_randint(rng::PCG64, size) = bounded!(rng, size - 1)

function interval!(rng::PCG64, maximum::Integer)
    maximum == 0 && return 0
    mask = UInt32(maximum)
    for shift in (1, 2, 4, 8, 16)
        mask |= mask >> shift
    end
    while true
        v = next32!(rng) & mask
        v <= maximum && return Int(v)
    end
end

function pcg_shuffle!(rng, values)
    for i in length(values)-1:-1:1
        j = interval!(rng, i)
        values[i+1], values[j+1] = values[j+1], values[i+1]
    end
    values
end

function _sample(rng::PCG64, values, count)
    values = collect(values)
    n = length(values)
    0 <= count <= n || throw(ArgumentError("Invalid sample count"))
    if n > 10000 && count > n ÷ 50
        indices = collect(0:n-1)
        for i in n-1:-1:max(n - count, 1)
            j = bounded!(rng, i)
            indices[i+1], indices[j+1] = indices[j+1], indices[i+1]
        end
        return values[indices[n-count+1:n].+1]
    end
    seen = Set{Int}()
    indices = Int[]
    for j in n-count:n-1
        v = bounded!(rng, j)
        chosen = v in seen ? j : v
        push!(seen, chosen)
        push!(indices, chosen)
    end
    for i in count-1:-1:1
        j = bounded!(rng, i)
        indices[i+1], indices[j+1] = indices[j+1], indices[i+1]
    end
    values[indices.+1]
end
