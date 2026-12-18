function copy_input(::typeof(power), D::Diagonal, p::Real)
    d = diagview(D)
    return Diagonal(copyto!(similar(d, float(eltype(d))), d)), p
end

power!(A::AbstractMatrix, p::Real, alg::DefaultAlgorithm) = power!(A, p, select_algorithm(power!, (A, p), nothing; alg.kwargs...))
power!(A::AbstractMatrix, p::Real, out, alg::DefaultAlgorithm) = power!(A, p, out, select_algorithm(power!, (A, p), nothing; alg.kwargs...))

initialize_output(::typeof(power!), D::Diagonal, ::Real, ::DiagonalAlgorithm) = D

function check_input(::typeof(power!), D::Diagonal, p::Real, R::Diagonal, ::DiagonalAlgorithm)
    axes(D) == axes(R) || throw(DimensionMismatch("power input and output axes must match"))
    @check_scalar(R, D, float)
    D !== R && Base.mightalias(diagview(D), diagview(R)) &&
        throw(ArgumentError("overlapping power buffers"))
    return nothing
end

"""Resolve the negative-power cutoff before overwriting any input entries."""
function _power_cutoff(D::Diagonal, p::Real; atol = nothing, rtol = nothing)
    p >= 0 && return nothing
    d = diagview(D)
    if isnothing(atol) && isnothing(rtol)
        i = findfirst(iszero, d)
        isnothing(i) || throw(LinearAlgebra.SingularException(i))
        return nothing
    end
    a, r = something(atol, 0), something(rtol, 0)
    isfinite(a) && isfinite(r) && a >= 0 && r >= 0 ||
        throw(ArgumentError("power tolerances must be finite and nonnegative"))
    (iszero(r) || isempty(d)) && return a
    return max(a, r * maximum(abs, d))
end

"""Identify entries discarded by a regularized negative power."""
_power_discarded(x, cutoff) = iszero(x) || abs(x) < cutoff

"""Select a bounded set of exact exponents before broadcasting over a spectrum."""
function _with_power_kernel(f, p::Real)
    iszero(p) && return f(Val(0))
    p == 1 && return f(Val(1))
    p == -1 && return f(Val(-1))
    p == 0.5 && return f(Val(1 // 2))
    p == -0.5 && return f(Val(-1 // 2))
    p == 0.25 && return f(Val(1 // 4))
    p == -0.25 && return f(Val(-1 // 4))
    return f(p)
end

"""Evaluate a retained power, taking roots before reciprocals to avoid overflow."""
_power_value(x, p::Real) = x^p
_power_value(x, ::Val{0}) = one(x)
_power_value(x, ::Val{1}) = x
_power_value(x, ::Val{-1}) = inv(x)
_power_value(x, ::Val{1 // 2}) = sqrt(x)
_power_value(x, ::Val{-1 // 2}) = inv(sqrt(x))
_power_value(x, ::Val{1 // 4}) = sqrt(sqrt(x))
_power_value(x, ::Val{-1 // 4}) = inv(sqrt(sqrt(x)))

function power!(D::Diagonal, p::Real, R::Diagonal, alg::DiagonalAlgorithm)
    check_input(power!, D, p, R, alg)
    return _apply_power!(D, p, R, _power_cutoff(D, p; alg.kwargs...))
end

"""Specialize the diagonal broadcast on the resolved cutoff type."""
function _apply_power!(D::Diagonal, p::Real, R::Diagonal, cutoff)
    return _with_power_kernel(p) do k
        map_diagonal!(R, D) do x
            !isnothing(cutoff) && _power_discarded(x, cutoff) ? zero(float(x)) : _power_value(float(x), k)
        end
    end
end
