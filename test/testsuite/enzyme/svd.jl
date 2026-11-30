function test_enzyme_svd(T::Type, sz; kwargs...)
    summary_str = testargs_summary(T, sz)
    return @testset "Enzyme svd $summary_str" begin
        test_enzyme_svd_compact(T, sz; kwargs...)
        # TODO: Enzyme can't diff through complex BLAS gemm
        T <: Real && test_enzyme_svd_compact_rank_deficient(T, sz; kwargs...)
        test_enzyme_svd_full(T, sz; kwargs...)
        test_enzyme_svd_vals(T, sz; kwargs...)
        test_enzyme_svd_trunc(T, sz; kwargs...)
    end
end

"""
    test_enzyme_svd_compact(T, sz; rng, atol, rtol)

Test the Enzyme forward- and reverse-mode AD rule for `svd_compact` and its in-place variant.
"""
function test_enzyme_svd_compact(
        T, sz;
        rng = TestSuite.rng, atol::Real = 0, rtol::Real = precision(T),
        fdm = enzyme_fdm(T)
    )
    return @testset "svd_compact: RT $RT, TA $TA" for RT in (Duplicated,), TA in (Duplicated,)
        A = instantiate_matrix(T, sz)
        alg = MatrixAlgebraKit.select_algorithm(svd_compact, A)
        USVᴴ, ΔUSVᴴ = ad_svd_compact_setup(A)
        test_reverse(svd_compact, RT, (A, TA), (alg, Const); atol, rtol, output_tangent = ΔUSVᴴ, fdm)
        test_reverse(call_and_zero!, RT, (svd_compact!, Const), (copy(A), TA), (alg, Const); atol, rtol, output_tangent = ΔUSVᴴ, fdm)
        test_forward(svd_compact, RT, (A, TA), (alg, Const); atol, rtol, fdm)
        test_forward(call_and_zero!, RT, (svd_compact!, Const), (copy(A), TA), (alg, Const); atol, rtol, fdm)
    end
end

"""
    test_enzyme_svd_compact_rank_deficient(T, sz; rng, atol, rtol)

Test the Enzyme forward- and reverse-mode AD rule for `svd_compact` and its in-place variant
on a rank-deficient matrix, through the gauge-invariant projectors onto its null spaces
(see [`svd_null_projector_wrapper`](@ref)).
"""
function test_enzyme_svd_compact_rank_deficient(
        T, sz;
        rng = TestSuite.rng, atol::Real = 0, rtol::Real = precision(T),
        fdm = enzyme_fdm(T)
    )
    return @testset "svd_compact rank deficient: RT $RT, TA $TA" for RT in (Duplicated,), TA in (Duplicated,)
        L, R = rank_deficient_factors(T, sz)
        alg = MatrixAlgebraKit.select_algorithm(svd_compact, L * R)
        test_reverse(svd_null_projector_wrapper, RT, (svd_compact, Const), (L, TA), (R, TA), (alg, Const); atol, rtol, fdm)
        test_reverse(svd!_null_projector_wrapper, RT, (svd_compact!, Const), (L, TA), (R, TA), (alg, Const); atol, rtol, fdm)
        test_forward(svd_null_projector_wrapper, RT, (svd_compact, Const), (L, TA), (R, TA), (alg, Const); atol, rtol, fdm)
        test_forward(svd!_null_projector_wrapper, RT, (svd_compact!, Const), (L, TA), (R, TA), (alg, Const); atol, rtol, fdm)
    end
end

"""
    test_enzyme_svd_full(T, sz; rng, atol, rtol)

Test the Enzyme forward- and reverse-mode AD rule for `svd_full` and its in-place variant. The
gauge-dependent extra columns of `U` and rows of `Vᴴ` are zeroed out in the cotangent.
"""
function test_enzyme_svd_full(
        T, sz;
        rng = TestSuite.rng, atol::Real = 0, rtol::Real = precision(T),
        fdm = enzyme_fdm(T)
    )
    return @testset "svd_full: RT $RT, TA $TA" for RT in (Duplicated,), TA in (Duplicated,)
        A = instantiate_matrix(T, sz)
        alg = MatrixAlgebraKit.select_algorithm(svd_full, A)
        USVᴴ, ΔUSVᴴ = ad_svd_full_setup(A)
        test_reverse(svd_full, RT, (A, TA), (alg, Const); atol, rtol, output_tangent = ΔUSVᴴ, fdm)
        test_reverse(call_and_zero!, RT, (svd_full!, Const), (copy(A), TA), (alg, Const); atol, rtol, output_tangent = ΔUSVᴴ, fdm)
        if size(A, 1) == size(A, 2) # finite differences check for free component is very finicky
            test_forward(svd_full, RT, (A, TA), (alg, Const); atol, rtol, fdm)
            test_forward(call_and_zero!, RT, (svd_full!, Const), (copy(A), TA), (alg, Const); atol, rtol, fdm)
        end
    end
end

"""
    test_enzyme_svd_vals(T, sz; rng, atol, rtol)

Test the Enzyme forward- and reverse-mode AD rule for `svd_vals` and its in-place variant.
"""
function test_enzyme_svd_vals(
        T, sz;
        rng = TestSuite.rng, atol::Real = 0, rtol::Real = precision(T),
        fdm = enzyme_fdm(T)
    )
    return @testset "svd_vals: RT $RT, TA $TA" for RT in (Duplicated,), TA in (Duplicated,)
        A = instantiate_matrix(T, sz)
        alg = MatrixAlgebraKit.select_algorithm(svd_vals, A)
        S, ΔS = ad_svd_vals_setup(A)
        test_reverse(svd_vals, RT, (A, TA), (alg, Const); atol, rtol, output_tangent = ΔS, fdm)
        test_reverse(call_and_zero!, RT, (svd_vals!, Const), (copy(A), TA), (alg, Const); atol, rtol, output_tangent = ΔS, fdm)
        test_forward(svd_vals, RT, (A, TA), (alg, Const); atol, rtol, fdm)
        test_forward(call_and_zero!, RT, (svd_vals!, Const), (copy(A), TA), (alg, Const); atol, rtol, fdm)
    end
end

"""
    test_enzyme_svd_trunc(T, sz; rng, atol, rtol)

Test the Enzyme reverse-mode AD rules for `svd_trunc`, `svd_trunc_no_error`, and their
in-place variants, over a range of truncation ranks and a tolerance-based truncation.
"""
function test_enzyme_svd_trunc(
        T, sz;
        rng = TestSuite.rng, atol::Real = 0, rtol::Real = precision(T),
        fdm = enzyme_fdm(T)
    )
    return @testset "svd_trunc reverse: RT $RT, TA $TA" for RT in (Duplicated,), TA in (Duplicated,)
        A = instantiate_matrix(T, sz)
        m, n = size(A)
        minmn = min(m, n)
        alg = MatrixAlgebraKit.select_algorithm(svd_compact, A)
        @testset "truncrank($r)" for r in round.(Int, range(1, minmn + 4, 4))
            trunc = truncrank(r)
            truncalg = TruncatedAlgorithm(alg, trunc)
            USVᴴ, _, ΔUSVᴴ, ΔUSVᴴtrunc = ad_svd_trunc_setup(A, truncalg)
            test_reverse(svd_trunc_no_error, RT, (A, TA), (truncalg, Const); atol, rtol, output_tangent = ΔUSVᴴtrunc, fdm)
            test_reverse(call_and_zero!, RT, (svd_trunc_no_error!, Const), (copy(A), TA), (truncalg, Const); atol, rtol, output_tangent = ΔUSVᴴtrunc, fdm)
            test_forward(svd_trunc_no_error, RT, (A, TA), (truncalg, Const); atol, rtol, fdm)
            test_forward(call_and_zero!, RT, (svd_trunc_no_error!, Const), (copy(A), TA), (truncalg, Const); atol, rtol, fdm)
        end
        @testset "trunctol" begin
            S = svd_vals(A, alg)
            trunc = trunctol(atol = midgap_tol(S))
            truncalg = TruncatedAlgorithm(alg, trunc)
            USVᴴ, _, ΔUSVᴴ, ΔUSVᴴtrunc = ad_svd_trunc_setup(A, truncalg)
            test_reverse(svd_trunc_no_error, RT, (A, TA), (truncalg, Const); atol, rtol, output_tangent = ΔUSVᴴtrunc, fdm)
            test_reverse(call_and_zero!, RT, (svd_trunc_no_error!, Const), (copy(A), TA), (truncalg, Const); atol, rtol, output_tangent = ΔUSVᴴtrunc, fdm)
            # use max range here to try to dodge issues when the gap between eigenvalues is close to the FD perturbation
            test_forward(svd_trunc_no_error, RT, (A, TA), (truncalg, Const); atol, rtol, fdm = EnzymeTestUtils.FiniteDifferences.central_fdm(5, 1, max_range = 1.0e-3))
            test_forward(call_and_zero!, RT, (svd_trunc_no_error!, Const), (copy(A), TA), (truncalg, Const); atol, rtol, fdm = EnzymeTestUtils.FiniteDifferences.central_fdm(5, 1, max_range = 1.0e-3))
        end
    end
end
