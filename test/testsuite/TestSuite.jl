# Based on the design of GPUArrays.jl

"""
    TestSuite

Suite of tests that may be used for all packages inheriting from MatrixAlgebraKit.

"""
module TestSuite

using Test
using MatrixAlgebraKit
using MatrixAlgebraKit: diagview
using LinearAlgebra: Diagonal, norm, istriu, istril, I, mul!
using Random, StableRNGs
using Mooncake
using AMDGPU, CUDA
using Enzyme, EnzymeTestUtils

const tests = Dict()

macro testsuite(name, ex)
    safe_name = lowercase(replace(replace(name, " " => "_"), "/" => "_"))
    fn = Symbol("test_", safe_name)
    return quote
        $(esc(fn))(AT; eltypes = supported_eltypes(AT, $(esc(fn)))) = $(esc(ex))(AT, eltypes)
        @assert !haskey(tests, $name) "testsuite already exists"
        tests[$name] = $fn
    end
end

testargs_summary(args...) = string(args)

const rng = StableRNG(123)
seed_rng!(seed) = Random.seed!(rng, seed)

instantiate_matrix(::Type{T}, size) where {T <: Number} = randn(rng, T, size)
instantiate_matrix(::Type{AT}, size) where {AT <: Array} = randn(rng, eltype(AT), size)
instantiate_matrix(::Type{AT}, size) where {AT <: CuArray} = CuArray(randn(rng, eltype(AT), size))
instantiate_matrix(::Type{AT}, size) where {AT <: ROCArray} = ROCArray(randn(rng, eltype(AT), size))
instantiate_matrix(::Type{AT}, size) where {AT <: Diagonal} = Diagonal(randn(rng, eltype(AT), size))
instantiate_matrix(::Type{AT}, size) where {T, AT <: Diagonal{T, <:CuVector}} = Diagonal(CuArray(randn(rng, eltype(AT), size)))
instantiate_matrix(::Type{AT}, size) where {T, AT <: Diagonal{T, <:ROCVector}} = Diagonal(ROCArray(randn(rng, eltype(AT), size)))

# Collect a batch of separately-allocated matrices into a single contiguous batch, transferring
# the array data itself rather than a list of pointers into it. For the GPU eltypes the copies
# stay device-to-device.
function _collect_batch(As::AbstractVector{<:AbstractMatrix})
    B = similar(first(As), (size(first(As))..., length(As)))
    for (i, A) in enumerate(As)
        copyto!(view(B, :, :, i), A)
    end
    return B
end
device_batch(As::AbstractVector{<:Array}) = _collect_batch(As)
device_batch(As::AbstractVector{<:CuArray}) = _collect_batch(As)
device_batch(As::AbstractVector{<:ROCArray}) = _collect_batch(As)

precision(::Type{T}) where {T <: Number} = sqrt(eps(real(T)))
precision(::Type{T}) where {T} = precision(eltype(T))

function has_positive_diagonal(A)
    T = eltype(A)
    return if T <: Real
        all(≥(zero(T)), diagview(A))
    else
        all(≥(zero(real(T))), real(diagview(A))) &&
            all(≈(zero(real(T))), imag(diagview(A)))
    end
end
isleftnull(N, A; atol::Real = 0, rtol::Real = precision(eltype(A))) =
    isapprox(norm(A' * N), 0; atol = max(atol, norm(A) * rtol))

isrightnull(Nᴴ, A; atol::Real = 0, rtol::Real = precision(eltype(A))) =
    isapprox(norm(A * Nᴴ'), 0; atol = max(atol, norm(A) * rtol))

is_positive(::MatrixAlgebraKit.AbstractAlgorithm) = false
is_pivoted(::MatrixAlgebraKit.AbstractAlgorithm) = false
is_positive(alg::MatrixAlgebraKit.Householder) = alg.positive
is_pivoted(alg::MatrixAlgebraKit.Householder) = alg.pivoted
is_positive(alg::MatrixAlgebraKit.LAPACK_HouseholderQR) = alg.positive
is_pivoted(alg::MatrixAlgebraKit.LAPACK_HouseholderQR) = alg.pivoted
is_positive(alg::MatrixAlgebraKit.LAPACK_HouseholderLQ) = alg.positive
is_pivoted(alg::MatrixAlgebraKit.LAPACK_HouseholderLQ) = alg.pivoted
is_positive(alg::MatrixAlgebraKit.CUSOLVER_HouseholderQR) = alg.positive
is_positive(alg::MatrixAlgebraKit.ROCSOLVER_HouseholderQR) = alg.positive
is_positive(alg::MatrixAlgebraKit.LQViaTransposedQR) = is_positive(alg.qr_alg)
is_pivoted(alg::MatrixAlgebraKit.LQViaTransposedQR) = is_pivoted(alg.qr_alg)

isleftcomplete(V, N) = V * V' + N * N' ≈ I
isleftcomplete(V::AnyCuMatrix, N::AnyCuMatrix) = isleftcomplete(collect(V), collect(N))
isleftcomplete(V::AnyROCMatrix, N::AnyROCMatrix) = isleftcomplete(collect(V), collect(N))
isleftcomplete(V::Diagonal{TV, <:AnyROCVector}, N::AnyROCMatrix) where {TV} = isleftcomplete(Diagonal(collect(V.diag)), collect(N))
isrightcomplete(Vᴴ, Nᴴ) = Vᴴ' * Vᴴ + Nᴴ' * Nᴴ ≈ I
isrightcomplete(V::AnyCuMatrix, N::AnyCuMatrix) = isrightcomplete(collect(V), collect(N))
isrightcomplete(V::AnyROCMatrix, N::AnyROCMatrix) = isrightcomplete(collect(V), collect(N))
isrightcomplete(V::Diagonal{TV, <:AnyROCVector}, N::AnyROCMatrix) where {TV} = isrightcomplete(Diagonal(collect(V.diag)), collect(N))

instantiate_unitary(T, A, sz) = qr_compact(randn!(similar(A, eltype(T), sz, sz)))[1]
# AMDGPU can't generate ComplexF32 random numbers
function instantiate_unitary(T, A::ROCMatrix{<:Complex}, sz)
    sqA = randn!(similar(A, real(eltype(T)), sz, sz)) .+ im .* randn!(similar(A, real(eltype(T)), sz, sz))
    return qr_compact(sqA)[1]
end
instantiate_unitary(::Type{<:Diagonal}, A, sz) = Diagonal(fill!(similar(parent(A), eltype(A), sz), one(eltype(A))))

function instantiate_rank_deficient_matrix(T, sz; trunc = truncrank(div(min(sz...), 2)))
    A = instantiate_matrix(T, sz)
    V, C = left_orth!(A; trunc)
    return mul!(A, V, C)
end

function instantiate_rank_deficient_matrix(::Type{T}, sz; trunc = truncrank(div(min(sz...), 2))) where {T <: Diagonal}
    A = instantiate_matrix(eltype(T), sz)
    V, C = left_orth!(A; trunc)
    return Diagonal(diag(mul!(A, V, C)))
end

# Matrix functions such as `squareroot`, `logarithm` and fractional `power` are only defined
# for matrices whose spectrum avoids (part of) the negative real axis, so their tests need
# matrices with a controlled spectrum rather than the plain `randn` of `instantiate_matrix`.

# Spectral radius at most one, so that `exponential` stays well inside the principal branch and
# `logarithm` inverts it.
function instantiate_smallnorm_matrix(T, sz)
    A = instantiate_matrix(T, sz)
    return A / norm(A)
end

# Spectrum inside the unit disk around 1, i.e. clear of the negative real axis and of zero.
instantiate_offaxis_matrix(T, sz) = instantiate_smallnorm_matrix(T, sz) + I

# Hermitian positive definite, so that the `eigh`-based algorithms apply.
function instantiate_posdef_matrix(T, sz)
    A = instantiate_matrix(T, sz)
    return project_hermitian!(A * A') + I
end

# Rebuild `alg` with an explicit `domain_atol`, so that the domain tests can exercise the tolerance
# without every caller having to spell out the inner decomposition algorithm a second time.
with_domain_atol(alg::MatrixFunctionViaEig, atol) = MatrixFunctionViaEig(alg.eig_alg; domain_atol = atol)
with_domain_atol(alg::MatrixFunctionViaEigh, atol) = MatrixFunctionViaEigh(alg.eigh_alg; domain_atol = atol)
with_domain_atol(::MatrixAlgebraKit.DiagonalAlgorithm, atol) = DiagonalAlgorithm(; domain_atol = atol)
with_domain_atol(::MatrixFunctionViaLA, atol) = MatrixFunctionViaLA(; domain_atol = atol)

# A tolerance generous enough to admit an eigenvalue at `-√eps`. For `MatrixFunctionViaLA` it bounds
# the imaginary part of the result rather than the spectrum, which sits on a coarser scale.
domain_test_atol(::MatrixAlgebraKit.AbstractAlgorithm, R) = cbrt(eps(R))
domain_test_atol(::MatrixFunctionViaLA, R) = one(R) / 2

# Hermitian with the prescribed (real) spectrum `λ`, for probing the domain boundary.
function instantiate_hermitian_spectrum(T, sz, λ)
    A = instantiate_matrix(T, sz)
    n = size(A, 1)
    @assert length(λ) == n
    dv = A isa Diagonal ? diagview(A) : A
    Ddiag = similar(dv, eltype(A), n)
    # convert on the host first: `copyto!` onto a device array does not convert eltypes
    copyto!(Ddiag, convert(Vector{eltype(A)}, collect(λ)))
    A isa Diagonal && return Diagonal(Ddiag)
    V = instantiate_unitary(T, A, n)
    return project_hermitian!(V * Diagonal(Ddiag) * V')
end

include("ad_utils.jl")

include("projections.jl")

# Decompositions
# --------------
include("decompositions/qr.jl")
include("decompositions/lq.jl")
include("decompositions/polar.jl")
include("decompositions/schur.jl")
include("decompositions/eig.jl")
include("decompositions/eigh.jl")
include("decompositions/orthnull.jl")
include("decompositions/svd.jl")

# Matrix functions
# ----------------
include("matrixfunctions/exponential.jl")
include("matrixfunctions/squareroot.jl")
include("matrixfunctions/logarithm.jl")
include("matrixfunctions/power.jl")

# Mooncake
# --------
include("mooncake/mooncake.jl")
include("mooncake/qr.jl")
include("mooncake/lq.jl")
include("mooncake/eig.jl")
include("mooncake/eigh.jl")
include("mooncake/svd.jl")
include("mooncake/polar.jl")
include("mooncake/orthnull.jl")
include("mooncake/projections.jl")

include("chainrules.jl")

# Enzyme
# ------
include("enzyme/eig.jl")
include("enzyme/eigh.jl")
include("enzyme/qr.jl")
include("enzyme/lq.jl")
include("enzyme/svd.jl")
include("enzyme/polar.jl")
include("enzyme/orthnull.jl")
include("enzyme/projections.jl")

end
