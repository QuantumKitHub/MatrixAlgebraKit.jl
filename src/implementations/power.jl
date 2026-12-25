# Inputs
# ------
copy_input(::typeof(power), A::AbstractMatrix, p::Real) = _matrixfunction_copy_input(A), p

function check_input(::typeof(power!), A::AbstractMatrix, p::Real, powA, alg::AbstractAlgorithm)
    return _matrixfunction_check_input(A, powA, alg)
end

# Algorithm selection
# -------------------
power!(A::AbstractMatrix, p::Real, alg::DefaultAlgorithm) = power!(A, p, select_algorithm(power!, (A, p), nothing; alg.kwargs...))
power!(A::AbstractMatrix, p::Real, out, alg::DefaultAlgorithm) = power!(A, p, out, select_algorithm(power!, (A, p), nothing; alg.kwargs...))

# Outputs
# -------
initialize_output(::typeof(power!), A::AbstractMatrix, p::Real, ::AbstractAlgorithm) = A


# Implementation
# --------------
function power!(A::AbstractMatrix, p::Real, powA, alg::MatrixFunctionViaLA)
    check_input(power!, A, p, powA, alg)
    domain_atol = _la_domain_atol(alg, power!)
    iszero(p) && return one!(powA)
    isone(p) && ((powA === A || copy!(powA, A)); return powA)
    powAc = A^p
    if eltype(powAc) <: Complex && !(eltype(powA) <: Complex)
        _la_project_real!(powA, powAc, domain_atol, power!)
    else
        copy!(powA, powAc)
    end
    return powA
end

function power!(A::AbstractMatrix, p::Real, powA, alg::MatrixFunctionViaEigh)
    check_input(power!, A, p, powA, alg)
    iszero(p) && return one!(powA)
    isone(p) && ((powA === A || copy!(powA, A)); return powA)
    D, V = eigh_full!(A, alg.eigh_alg)
    # only a positive fractional exponent clamps, so only then is the default tolerance needed
    λ = diagview(D)
    atol = p > 0 && !isinteger(p) ? _resolve_domain_atol(λ, alg) : zero(real(eltype(λ)))
    diag_alg = DiagonalAlgorithm(; domain_atol = atol)
    if isinteger(p)
        _apply_eigh!(powA, V, power!(D, p, D, diag_alg))
    else
        # `A^p = (V * D^(p/2)) * (V * D^(p/2))'` is hermitian by construction
        _mul_herm!(powA, rmul!(V, power!(D, p / 2, D, diag_alg)))
    end
    return powA
end

function power!(A::AbstractMatrix, p::Real, powA, alg::MatrixFunctionViaEig)
    check_input(power!, A, p, powA, alg)
    iszero(p) && return one!(powA)
    isone(p) && ((powA === A || copy!(powA, A)); return powA)
    D, V = eig_full!(A, alg.eig_alg)
    λ = diagview(D)
    # only a fractional power of a real matrix needs the spectrum off the negative real axis;
    # the remaining domain checks happen in the `DiagonalAlgorithm` kernel on the complex spectrum
    if eltype(A) <: Real && !isinteger(p)
        p < 0 ? _check_excluded_domain(λ) : _clamp_domain_eigenvalues!(λ, _resolve_domain_atol(λ, alg))
    end
    return _apply_eig!(powA, V, power!(D, p, D, DiagonalAlgorithm()))
end

# Diagonal logic
# --------------
# The elementwise kernel, separated out so that specific exponents can be specialized.
_power_value(x, p::Real) = x^p

function power!(A::AbstractMatrix, p::Real, powA, alg::DiagonalAlgorithm)
    check_input(power!, A, p, powA, alg)
    iszero(p) && return one!(powA)
    isone(p) && ((powA === A || copy!(powA, A)); return powA)
    λ = diagview(A)
    if p < 0
        # a negative exponent excludes the origin from the domain, whether or not it is an integer,
        # so there is no boundary to clamp onto and `domain_atol` plays no role
        _check_nonzero_eigenvalues(λ)
        eltype(λ) <: Real && !isinteger(p) && _check_excluded_domain(λ)
    elseif eltype(λ) <: Real && !isinteger(p)
        # `0^p = 0` for `p > 0`, so the domain includes its boundary and roundoff-negative
        # eigenvalues are clamped onto it
        atol = _resolve_domain_atol(λ, alg)
        λmin = _min_negative_eigenvalue(λ, atol)
        λmin < -atol && throw_negative_eigenvalue(λmin, atol, _negative_axis_description(λ))
        return map_diagonal!(x -> _power_value(max(x, zero(x)), p), powA, A)
    end
    return map_diagonal!(x -> _power_value(x, p), powA, A)
end
