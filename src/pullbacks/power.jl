"""Divided differences on the retained spectrum, including repeated entries."""
_power_slope(::Val{0}, x, y, r, s) = zero(r)
_power_slope(::Val{1}, x, y, r, s) = one(r)
_power_slope(::Val{-1}, x, y, r, s) = -r * s
_power_slope(::Val{1 // 2}, x, y, r, s) = inv(r + s)
_power_slope(::Val{1 // 4}, x, y, r, s) = inv((r + s) * (r^2 + s^2))
function _power_slope(::Val{p}, x, y, r, s) where {p}
    # The divided difference of 1/f is -1/(f(x)f(y)) times that of f.
    return -r * s * _power_slope(Val(-p), x, y, inv(r), inv(s))
end
function _power_slope(p::Real, x, y, r, s)
    x == y && return p * x^(p - 1)
    # Use the relative difference only on a single branch of the logarithm.
    if abs(x - y) < abs(y) / 2 && (real(y) > 0 || signbit(imag(x)) == signbit(imag(y)))
        δ = (x - y) / y
        return (s / y) * (expm1(p * log1p(δ)) / δ)
    elseif abs(p) < 1 && abs(r - s) < abs(s) / 2
        # Small exponents can make even well-separated bases round to the same power.
        return s * expm1(p * (log(x) - log(y))) / (x - y)
    end
    return (r - s) / (x - y)
end

"""Pass matching buffer views and lazy divided differences to a derivative update."""
function _with_power_slopes(f, dst, src, D, R, p)
    _check_power_buffers(dst, src, D, R)
    diagonal = dst isa Diagonal || src isa Diagonal
    out, seed = diagonal ? (diagview(dst), diagview(src)) : (dst, src)
    d, z = diagview(D), diagview(R)
    0 < p < 1 && any(iszero, d) && throw(DomainError(p, "singular power derivative at zero"))
    row = diagonal ? identity : transpose
    return _with_power_kernel(p) do k
        function slope(x, y, r, s)
            x, y = float(x), float(y) # Subtract in floating point, including for unsigned inputs.
            if p < 0 && (iszero(r) || iszero(s))
                return r == s ? zero(r) : (r - s) / (x - y)
            end
            return _power_slope(k, x, y, r, s)
        end
        return f(out, seed, Base.Broadcast.broadcasted(slope, d, row(d), z, row(z)))
    end
end

"""Check the direction, destination and cached primals before applying a power derivative."""
function _check_power_buffers(dst, src, D, R)
    axes(dst) == axes(src) == axes(D) == axes(R) || throw(DimensionMismatch())
    @check_scalar(R, D, float)
    promote_type(eltype(dst), eltype(src), eltype(R)) == eltype(dst) ||
        throw(ArgumentError("incompatible power derivative destination type"))
    storage(A) = A isa Diagonal ? diagview(A) : A
    any(x -> Base.mightalias(storage(dst), storage(x)), (src, D, R)) &&
        throw(ArgumentError("power derivative destination must not alias its inputs"))
    return nothing
end

"""
    power_pullback!(dA, D::Diagonal, R::Diagonal, G, p::Real) -> dA

Add the adjoint matrix derivative of [`power`](@ref) at `D` applied to `G` to `dA`, holding `p` fixed.
Use the unmodified result `R = power(D, p; ...)` and the original input.
A diagonal destination accumulates only the diagonal part of the cotangent.
For negative powers, zero entries of `R` indicate discarded modes, so retained powers must not underflow to zero.
"""
function power_pullback!(dA::AbstractMatrix, D::Diagonal, R::Diagonal, G::AbstractMatrix, p::Real)
    _with_power_slopes(dA, G, D, R, p) do dst, src, L
        dst .+= conj.(L) .* src
    end
    return dA
end
