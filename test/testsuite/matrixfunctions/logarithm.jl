using TestExtras
using LinearAlgebra: LinearAlgebra, I
using MatrixAlgebraKit: ishermitian

# `exponential` is the inverse of `logarithm` on the principal branch, and its default algorithm
# is backend-generic, so it serves as the reference invariant here.

function test_logarithm(T::Type, sz; kwargs...)
    summary_str = testargs_summary(T, sz)
    return @testset "logarithm $summary_str" begin
        A = instantiate_offaxis_matrix(T, sz)
        Ac = deepcopy(A)

        logA = @testinferred logarithm(A)
        @test eltype(logA) == eltype(A)
        @test exponential(logA) ≈ A
        @test A == Ac

        # the in-place method may not be able to reuse the provided output
        logA2 = @testinferred logarithm!(deepcopy(A), deepcopy(logA))
        @test logA2 ≈ logA
    end
end

function test_logarithm_algs(T::Type, sz, algs; kwargs...)
    summary_str = testargs_summary(T, sz)
    return @testset "logarithm algorithm $alg $summary_str" for alg in algs
        A = instantiate_offaxis_matrix(T, sz)
        Ac = deepcopy(A)

        logA = @testinferred logarithm(A, alg)
        @test eltype(logA) == eltype(A)
        @test exponential(logA) ≈ A
        @test A == Ac
    end
end

# See the corresponding comment in `squareroot.jl` for `exact_hermiticity`.
function test_logarithm_hermitian(
        T::Type, sz, algs;
        exact_hermiticity = true, test_spectrum = true, kwargs...
    )
    summary_str = testargs_summary(T, sz)
    return @testset "logarithm hermitian algorithm $alg $summary_str" for alg in algs
        A = instantiate_posdef_matrix(T, sz)
        Ac = deepcopy(A)

        logA = @testinferred logarithm(A, alg)
        @test eltype(logA) == eltype(A)
        @test exponential(logA) ≈ A
        @test A == Ac

        if exact_hermiticity
            @test ishermitian(logA)
            test_spectrum && @test eigh_vals(logA) ≈ log.(eigh_vals(A))
        else
            @test ishermitian(logA; rtol = precision(T))
        end
    end
end

# Domain handling. `logarithm` is undefined both on the negative real axis and at zero, so unlike
# `squareroot` there is no boundary to clamp a roundoff-negative eigenvalue onto, and `domain_atol`
# plays no role: the checks are exact, whatever the tolerance.
#
# `hermitian_output = true`: see `squareroot.jl`.
# `supports_domain_atol = false`: for `MatrixFunctionViaLA`, which inspects only the realness of
# the result rather than the spectrum, so it treats small eigenvalues differently.
function test_logarithm_domain(
        T::Type, sz, algs;
        hermitian_output = false, supports_domain_atol = true, kwargs...
    )
    R = real(eltype(T))
    n = sz isa Tuple ? first(sz) : sz
    summary_str = testargs_summary(T, sz)
    return @testset "logarithm domain algorithm $alg $summary_str" for alg in algs
        # eigenvalue on the negative real axis
        λ = collect(R, 1:n)
        λ[1] = -one(R)
        A = instantiate_hermitian_spectrum(T, sz, λ)

        if eltype(T) <: Real || hermitian_output
            @test_throws DomainError logarithm(A, alg)
        else
            logA = @testinferred logarithm(A, alg)
            @test exponential(logA) ≈ A
        end

        supports_domain_atol || continue

        # an exactly zero eigenvalue: no logarithm exists. Only exact input can carry one, as a
        # decomposition yields a roundoff-sized eigenvalue of either sign instead.
        if T <: Diagonal
            λzero = collect(R, 1:n)
            λzero[1] = zero(R)
            @test_throws DomainError logarithm(instantiate_hermitian_spectrum(T, sz, λzero), alg)
        end

        # a small negative eigenvalue: the origin is excluded from the domain, so there is no
        # boundary to clamp it onto and it is rejected however large `domain_atol` is
        λneg = collect(R, 1:n)
        λneg[1] = -sqrt(eps(R))
        Aneg = instantiate_hermitian_spectrum(T, sz, λneg)
        wide_alg = with_domain_atol(alg, domain_test_atol(alg, R))
        if eltype(T) <: Real || hermitian_output
            @test_throws DomainError logarithm(Aneg, alg)
            @test_throws DomainError logarithm(Aneg, wide_alg)
            # the reported value is the eigenvalue the decomposition produced
            err = try
                logarithm(Aneg, alg)
            catch e
                e
            end
            @test err isa DomainError && err.val < 0
        else
            # a complex matrix has a complex principal logarithm, however small the eigenvalue
            logAneg = @testinferred logarithm(Aneg, alg)
            @test exponential(logAneg) ≈ Aneg
        end

        # a small positive eigenvalue is in the domain, and yields a large but finite result
        λpos = collect(R, 1:n)
        λpos[1] = sqrt(eps(R))
        Apos = instantiate_hermitian_spectrum(T, sz, λpos)
        logApos = @testinferred logarithm(Apos, wide_alg)
        @test all(isfinite, logApos)
        @test exponential(logApos) ≈ Apos
    end
end

# Cross-check against `LinearAlgebra`, which only applies to host arrays. Pass
# `test_hermitian = false` for generic eltypes, as `LinearAlgebra` has no matrix functions for a
# `Hermitian` wrapper outside the BLAS floats.
#
# Note this must not be called for *dense* generic eltypes at all:
# `LinearAlgebra.log(::UpperTriangular{BigFloat})` does not terminate.
function test_logarithm_reference(T::Type, sz; test_hermitian = true, kwargs...)
    summary_str = testargs_summary(T, sz)
    return @testset "logarithm vs LinearAlgebra $summary_str" begin
        A = instantiate_offaxis_matrix(T, sz)
        @test logarithm(A) ≈ LinearAlgebra.log(A)

        if test_hermitian
            H = instantiate_posdef_matrix(T, sz)
            @test logarithm(H) ≈ LinearAlgebra.log(LinearAlgebra.Hermitian(H))
        end
    end
end
