"""
    test_mooncake_polar(T, sz; kwargs...)

Run all Mooncake AD tests for polar decompositions of element type `T` and size `sz`.
"""
function test_mooncake_polar(T::Type, sz; kwargs...)
    summary_str = testargs_summary(T, sz)
    return @testset "Mooncake polar $summary_str" begin
        test_mooncake_left_polar(T, sz; kwargs...)
        test_mooncake_right_polar(T, sz; kwargs...)
    end
end

"""
    test_mooncake_left_polar(T, sz; rng, atol, rtol)

Test the Mooncake forward- and reverse-mode AD rule for `left_polar` and its in-place variant.
Only runs for tall or square matrices (`m >= n`).
"""
function test_mooncake_left_polar(
        T, sz;
        rng = TestSuite.rng, atol::Real = 0, rtol::Real = precision(T)
    )
    return @testset "left_polar" begin
        A = instantiate_matrix(T, sz)
        m, n = size(A)
        @assert m >= n
        algs = A isa Diagonal ? (MatrixAlgebraKit.select_algorithm(left_polar, A),) :
            (MatrixAlgebraKit.PolarNewton(), MatrixAlgebraKit.PolarViaSVD(MatrixAlgebraKit.default_algorithm(svd_compact!, typeof(A))))
        @testset for alg in algs
            A = instantiate_matrix(T, sz)
            WP, ΔWP = ad_left_polar_setup(A)
            output_tangent = Mooncake.primal_to_tangent!!(Mooncake.zero_tangent(WP), ΔWP)

            Mooncake.TestUtils.test_rule(
                rng, left_polar, A, alg;
                output_tangent, atol, rtol, is_primitive = !(alg isa MatrixAlgebraKit.PolarViaSVD)
            )
            Mooncake.TestUtils.test_rule(
                rng, call_and_zero!, left_polar!, A, alg;
                output_tangent, atol, rtol, is_primitive = false
            )

            # PolarNewton requires a nonsingular input in the square case
            alg isa MatrixAlgebraKit.PolarNewton && m == n && continue
            A = instantiate_rank_deficient_matrix(T, (m, n))
            Mooncake.TestUtils.test_rule(
                rng, polar_P_wrapper, left_polar, A, alg;
                atol, rtol, is_primitive = false
            )
            L, R = rank_deficient_factors(T, (m, n))
            Mooncake.TestUtils.test_rule(
                rng, left_polar_rank_deficient_wrapper, left_polar, L, R, alg;
                atol, rtol, is_primitive = false
            )
            Mooncake.TestUtils.test_rule(
                rng, left_polar!_rank_deficient_wrapper, left_polar!, L, R, alg;
                atol, rtol, is_primitive = false
            )
        end
    end
end

"""
    test_mooncake_right_polar(T, sz; rng, atol, rtol)

Test the Mooncake forward- and reverse-mode AD rule for `right_polar` and its in-place variant.
Only runs for wide or square matrices (`m <= n`).
"""
function test_mooncake_right_polar(
        T, sz;
        rng = TestSuite.rng, atol::Real = 0, rtol::Real = precision(T)
    )
    return @testset "right_polar" begin
        A = instantiate_matrix(T, sz)
        m, n = size(A)
        @assert m <= n
        algs = A isa Diagonal ? (MatrixAlgebraKit.select_algorithm(right_polar, A),) :
            (MatrixAlgebraKit.PolarNewton(), MatrixAlgebraKit.PolarViaSVD(MatrixAlgebraKit.default_algorithm(svd_compact!, typeof(A))))
        @testset for alg in algs
            A = instantiate_matrix(T, sz)
            PWᴴ, ΔPWᴴ = ad_right_polar_setup(A)
            output_tangent = Mooncake.primal_to_tangent!!(Mooncake.zero_tangent(PWᴴ), ΔPWᴴ)

            Mooncake.TestUtils.test_rule(
                rng, right_polar, A, alg;
                output_tangent, atol, rtol, is_primitive = !(alg isa MatrixAlgebraKit.PolarViaSVD)
            )
            Mooncake.TestUtils.test_rule(
                rng, call_and_zero!, right_polar!, A, alg;
                output_tangent, atol, rtol, is_primitive = false
            )

            # PolarNewton requires a nonsingular input in the square case
            alg isa MatrixAlgebraKit.PolarNewton && m == n && continue
            A = instantiate_rank_deficient_matrix(T, (m, n))
            Mooncake.TestUtils.test_rule(
                rng, polar_P_wrapper, right_polar, A, alg;
                atol, rtol, is_primitive = false
            )
            L, R = rank_deficient_factors(T, (m, n))
            Mooncake.TestUtils.test_rule(
                rng, right_polar_rank_deficient_wrapper, right_polar, L, R, alg;
                atol, rtol, is_primitive = false
            )
            Mooncake.TestUtils.test_rule(
                rng, right_polar!_rank_deficient_wrapper, right_polar!, L, R, alg;
                atol, rtol, is_primitive = false
            )
        end
    end
end
