"""
    test_enzyme_polar(T, sz; kwargs...)

Run all Enzyme AD tests for polar decompositions of element type `T` and size `sz`.
"""
function test_enzyme_polar(T::Type, sz; kwargs...)
    summary_str = testargs_summary(T, sz)
    return @testset "Enzyme polar $summary_str" begin
        test_enzyme_left_polar(T, sz; kwargs...)
        test_enzyme_right_polar(T, sz; kwargs...)
    end
end

"""
    test_enzyme_left_polar(T, sz; rng, atol, rtol)

Test the Enzyme forward- and reverse-mode AD rule for `left_polar` and its in-place variant.
Only runs for tall or square matrices (`m >= n`).
"""
function test_enzyme_left_polar(
        T, sz;
        rng = TestSuite.rng, atol::Real = 0, rtol::Real = precision(T)
    )
    return @testset "left_polar: RT $RT, TA $TA" for RT in (Duplicated,), TA in (Duplicated,)
        A = instantiate_matrix(T, sz)
        m, n = size(A)
        if m >= n
            # test both PolarNewton and PolarViaSVD
            algs = A isa Diagonal ? (MatrixAlgebraKit.select_algorithm(left_polar, A),) :
                                    (MatrixAlgebraKit.PolarNewton(), MatrixAlgebraKit.PolarViaSVD(MatrixAlgebraKit.default_algorithm(svd_compact!, typeof(A))))
            @testset for alg in algs
                A = instantiate_matrix(T, sz)
                WP, ΔWP = ad_left_polar_setup(A)
                test_reverse(left_polar, RT, (A, TA), (alg, Const); atol, rtol)
                test_reverse(call_and_zero!, RT, (left_polar!, Const), (A, TA), (alg, Const); atol, rtol)
                A = instantiate_matrix(T, sz)
                # TODO: Enzyme's forward rule for fwd complex BLAS gemm is wrong 
                if !(eltype(T) <: Complex && alg isa MatrixAlgebraKit.PolarViaSVD)
                    test_forward(left_polar, RT, (A, TA), (alg, Const); atol, rtol)
                    test_forward(call_and_zero!, RT, (left_polar!, Const), (A, TA), (alg, Const); atol, rtol)
                end

                A = instantiate_rank_deficient_matrix(T, sz)
                test_reverse(polar_P_wrapper, RT, (left_polar, Const), (A, TA), (alg, Const); atol, rtol, fdm = rank_deficient_fdm)
                test_forward(polar_P_wrapper, RT, (left_polar, Const), (A, TA), (alg, Const); atol, rtol, fdm = rank_deficient_fdm)
                # TODO: Enzyme can't diff through complex BLAS gemm
                if eltype(T) <: Real
                    L, R = rank_deficient_factors(T, sz)
                    for wrapper in (left_polar_rank_deficient_wrapper, left_polar!_rank_deficient_wrapper)
                        f = wrapper === left_polar_rank_deficient_wrapper ? left_polar : left_polar!
                        test_reverse(wrapper, RT, (f, Const), (L, TA), (R, TA), (alg, Const); atol, rtol)
                        test_forward(wrapper, RT, (f, Const), (L, TA), (R, TA), (alg, Const); atol, rtol)
                    end
                end
            end
        end
    end
end

"""
    test_enzyme_right_polar(T, sz; rng, atol, rtol)

Test the Enzyme forward- and reverse-mode AD rule for `right_polar` and its in-place variant.
Only runs for wide or square matrices (`m <= n`).
"""
function test_enzyme_right_polar(
        T, sz;
        rng = TestSuite.rng, atol::Real = 0, rtol::Real = precision(T)
    )
    return @testset "right_polar: RT $RT, TA $TA" for RT in (Duplicated,), TA in (Duplicated,)
        A = instantiate_matrix(T, sz)
        m, n = size(A)
        if m <= n
            # test both PolarNewton and PolarViaSVD
            algs = A isa Diagonal ? (MatrixAlgebraKit.select_algorithm(right_polar, A),) :
                                    (MatrixAlgebraKit.PolarNewton(), MatrixAlgebraKit.PolarViaSVD(MatrixAlgebraKit.default_algorithm(svd_compact!, typeof(A))))
            @testset for alg in algs
                A = instantiate_matrix(T, sz)
                PWᴴ, ΔPWᴴ = ad_right_polar_setup(A)
                test_reverse(right_polar, RT, (A, TA), (alg, Const); atol, rtol)
                test_reverse(call_and_zero!, RT, (right_polar!, Const), (A, TA), (alg, Const); atol, rtol)
                A = instantiate_matrix(T, sz)
                # TODO: Enzyme's forward rule for fwd complex BLAS gemm is wrong 
                if !(eltype(T) <: Complex && alg isa MatrixAlgebraKit.PolarViaSVD)
                    test_forward(right_polar, RT, (A, TA), (alg, Const); atol, rtol)
                    test_forward(call_and_zero!, RT, (right_polar!, Const), (A, TA), (alg, Const); atol, rtol)
                end

                A = instantiate_rank_deficient_matrix(T, sz)
                test_reverse(polar_P_wrapper, RT, (right_polar, Const), (A, TA), (alg, Const); atol, rtol, fdm = rank_deficient_fdm)
                test_forward(polar_P_wrapper, RT, (right_polar, Const), (A, TA), (alg, Const); atol, rtol, fdm = rank_deficient_fdm)
                # TODO: Enzyme can't diff through complex BLAS gemm
                if eltype(T) <: Real
                    L, R = rank_deficient_factors(T, sz)
                    for wrapper in (right_polar_rank_deficient_wrapper, right_polar!_rank_deficient_wrapper)
                        f = wrapper === right_polar_rank_deficient_wrapper ? right_polar : right_polar!
                        test_reverse(wrapper, RT, (f, Const), (L, TA), (R, TA), (alg, Const); atol, rtol)
                        test_forward(wrapper, RT, (f, Const), (L, TA), (R, TA), (alg, Const); atol, rtol)
                    end
                end
            end
        end
    end
end
