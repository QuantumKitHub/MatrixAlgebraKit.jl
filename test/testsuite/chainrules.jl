using MatrixAlgebraKit
using ChainRulesCore, ChainRulesTestUtils, Zygote
using MatrixAlgebraKit: diagview, TruncatedAlgorithm, PolarViaSVD
using LinearAlgebra: UpperTriangular, Diagonal, Hermitian, mul!, diag, dot

for f in
    (
        :qr_compact, :qr_full, :qr_null, :lq_compact, :lq_full, :lq_null,
        :eig_full, :eig_trunc, :eig_vals, :eigh_full, :eigh_trunc, :eigh_vals,
        :eig_trunc_no_error, :eigh_trunc_no_error,
        :svd_compact, :svd_full, :svd_trunc, :svd_trunc_no_error, :svd_vals,
        :left_polar, :right_polar,
    )
    copy_f = Symbol(:cr_copy_, f)
    f! = Symbol(f, '!')
    _hermitian = startswith(string(f), "eigh")
    @eval begin
        function $copy_f(input, alg)
            if $_hermitian
                input = project_hermitian(input)
            end
            return $f(input, alg)
        end
        function ChainRulesCore.rrule(::typeof($copy_f), input, alg)
            output = MatrixAlgebraKit.initialize_output($f!, input, alg)
            if $_hermitian
                input = project_hermitian(input)
            else
                input = copy(input)
            end
            output, pb = ChainRulesCore.rrule($f!, input, output, alg)
            return output, x -> (NoTangent(), pb(x)[2], NoTangent())
        end
    end
end

function test_chainrules(T::Type, sz; kwargs...)
    summary_str = testargs_summary(T, sz)
    return @testset "Chainrules AD $summary_str" begin
        test_chainrules_qr(T, sz; kwargs...)
        test_chainrules_lq(T, sz; kwargs...)
        if length(sz) == 1 || sz[1] == sz[2]
            test_chainrules_eig(T, sz; kwargs...)
            test_chainrules_eigh(T, sz; kwargs...)
        end
        test_chainrules_svd(T, sz; kwargs...)
        test_chainrules_polar(T, sz; kwargs...)
        test_chainrules_orthnull(T, sz; kwargs...)
        test_chainrules_projections(T, sz; kwargs...)
    end
end

function test_chainrules_qr(
        T::Type, sz;
        atol::Real = 0, rtol::Real = precision(T),
        kwargs...
    )
    summary_str = testargs_summary(T, sz)
    return @testset "QR ChainRules AD rules $summary_str" begin
        A = instantiate_matrix(T, sz)
        config = Zygote.ZygoteRuleConfig()
        alg = MatrixAlgebraKit.default_qr_algorithm(A)
        @testset "qr_compact" begin
            QR, ΔQR = ad_qr_compact_setup(A)
            ΔQ, ΔR = ΔQR
            ΔQR_copy = deepcopy(ΔQR)
            test_rrule(
                cr_copy_qr_compact, A, alg ⊢ NoTangent();
                output_tangent = ΔQR, atol = atol, rtol = rtol
            )
            @test isequal(ΔQR, ΔQR_copy)
            test_rrule(
                config, qr_compact, A;
                fkwargs = (; positive = true), output_tangent = ΔQR,
                atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔQR, ΔQR_copy)
            ΔQ_copy = deepcopy(ΔQ)
            test_rrule(
                config, first ∘ qr_compact, A;
                fkwargs = (; positive = true), output_tangent = ΔQ,
                atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔQ, ΔQ_copy)
            ΔR_copy = deepcopy(ΔR)
            test_rrule(
                config, last ∘ qr_compact, A;
                fkwargs = (; positive = true), output_tangent = ΔR,
                atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔR, ΔR_copy)
        end
        @testset "qr_null" begin
            N, ΔN = ad_qr_null_setup(A)
            ΔN_copy = deepcopy(ΔN)
            test_rrule(
                cr_copy_qr_null, A, alg ⊢ NoTangent();
                output_tangent = ΔN, atol = atol, rtol = rtol
            )
            @test isequal(ΔN, ΔN_copy)
            test_rrule(
                config, qr_null, A;
                fkwargs = (; positive = true), output_tangent = ΔN,
                atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔN, ΔN_copy)
            m, n = size(A)
        end
        @testset "qr_full" begin
            QR, ΔQR = ad_qr_full_setup(A)
            ΔQR_copy = deepcopy(ΔQR)
            test_rrule(
                cr_copy_qr_full, A, alg ⊢ NoTangent();
                output_tangent = ΔQR, atol = atol, rtol = rtol
            )
            @test isequal(ΔQR, ΔQR_copy)
            test_rrule(
                config, qr_full, A;
                fkwargs = (; positive = true), output_tangent = ΔQR,
                atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔQR, ΔQR_copy)
            m, n = size(A)
        end
        @testset "qr_compact - rank-deficient A" begin
            m, n = size(A)
            r = min(m, n) - 5
            Ard = instantiate_matrix(T, (m, r)) * instantiate_matrix(T, (r, n))
            QR, ΔQR = ad_qr_compact_setup(Ard)
            ΔQ, ΔR = ΔQR
            ΔQR_copy = deepcopy(ΔQR)
            test_rrule(
                cr_copy_qr_compact, Ard, alg ⊢ NoTangent();
                output_tangent = ΔQR, atol = atol, rtol = rtol
            )
            @test isequal(ΔQR, ΔQR_copy)
            test_rrule(
                config, qr_compact, Ard;
                fkwargs = (; positive = true), output_tangent = ΔQR,
                atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔQR, ΔQR_copy)
        end
    end
end

function test_chainrules_lq(
        T::Type, sz;
        atol::Real = 0, rtol::Real = precision(T),
        kwargs...
    )
    summary_str = testargs_summary(T, sz)
    return @testset "LQ Chainrules AD rules $summary_str" begin
        A = instantiate_matrix(T, sz)
        m, n = size(A)
        config = Zygote.ZygoteRuleConfig()
        alg = MatrixAlgebraKit.default_lq_algorithm(A)
        @testset "lq_compact" begin
            LQ, ΔLQ = ad_lq_compact_setup(A)
            ΔL, ΔQ = ΔLQ
            ΔLQ_copy = deepcopy(ΔLQ)
            test_rrule(
                cr_copy_lq_compact, A, alg ⊢ NoTangent();
                output_tangent = ΔLQ, atol = atol, rtol = rtol
            )
            @test isequal(ΔLQ, ΔLQ_copy)
            test_rrule(
                config, lq_compact, A;
                fkwargs = (; positive = true), output_tangent = ΔLQ,
                atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔLQ, ΔLQ_copy)
            ΔL_copy = deepcopy(ΔL)
            test_rrule(
                config, first ∘ lq_compact, A;
                fkwargs = (; positive = true), output_tangent = ΔL,
                atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔL, ΔL_copy)
            ΔQ_copy = deepcopy(ΔQ)
            test_rrule(
                config, last ∘ lq_compact, A;
                fkwargs = (; positive = true), output_tangent = ΔQ,
                atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔQ, ΔQ_copy)
        end
        @testset "lq_null" begin
            Nᴴ, ΔNᴴ = ad_lq_null_setup(A)
            ΔNᴴ_copy = deepcopy(ΔNᴴ)
            test_rrule(
                cr_copy_lq_null, A, alg ⊢ NoTangent();
                output_tangent = ΔNᴴ, atol = atol, rtol = rtol
            )
            @test isequal(ΔNᴴ, ΔNᴴ_copy)
            test_rrule(
                config, lq_null, A;
                fkwargs = (; positive = true), output_tangent = ΔNᴴ,
                atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔNᴴ, ΔNᴴ_copy)
        end
        @testset "lq_full" begin
            LQ, ΔLQ = ad_lq_full_setup(A)
            ΔLQ_copy = deepcopy(ΔLQ)
            test_rrule(
                cr_copy_lq_full, A, alg ⊢ NoTangent();
                output_tangent = ΔLQ, atol = atol, rtol = rtol
            )
            @test isequal(ΔLQ, ΔLQ_copy)
            test_rrule(
                config, lq_full, A;
                fkwargs = (; positive = true), output_tangent = ΔLQ,
                atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔLQ, ΔLQ_copy)
        end
        @testset "lq_compact - rank-deficient A" begin
            m, n = size(A)
            r = min(m, n) - 5
            Ard = instantiate_matrix(T, (m, r)) * instantiate_matrix(T, (r, n))
            LQ, ΔLQ = ad_lq_compact_setup(Ard)
            ΔLQ_copy = deepcopy(ΔLQ)
            test_rrule(
                cr_copy_lq_compact, Ard, alg ⊢ NoTangent();
                output_tangent = ΔLQ, atol = atol, rtol = rtol
            )
            @test isequal(ΔLQ, ΔLQ_copy)
            test_rrule(
                config, lq_compact, Ard;
                fkwargs = (; positive = true), output_tangent = ΔLQ,
                atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔLQ, ΔLQ_copy)
        end
    end
end

function test_chainrules_eig(
        T::Type, sz;
        atol::Real = 0, rtol::Real = precision(T),
        kwargs...
    )
    summary_str = testargs_summary(T, sz)
    return @testset "EIG Chainrules AD rules $summary_str" begin
        A = make_eig_matrix(T, sz)
        m = size(A, 1)
        config = Zygote.ZygoteRuleConfig()
        alg = MatrixAlgebraKit.default_eig_algorithm(A)
        @testset "eig_full" begin
            DV, ΔDV = ad_eig_full_setup(A)
            ΔD, ΔV = ΔDV
            ΔDV_copy = deepcopy(ΔDV)
            test_rrule(
                cr_copy_eig_full, A, alg ⊢ NoTangent(); output_tangent = ΔDV, atol, rtol
            )
            @test isequal(ΔDV, ΔDV_copy)
            test_rrule(
                config, eig_full, A, alg ⊢ NoTangent();
                output_tangent = ΔDV, atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔDV, ΔDV_copy)
            ΔD_copy = deepcopy(ΔD)
            test_rrule(
                config, first ∘ eig_full, A, alg ⊢ NoTangent();
                output_tangent = ΔD, atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔD, ΔD_copy)
            ΔV_copy = deepcopy(ΔV)
            test_rrule(
                config, last ∘ eig_full, A, alg ⊢ NoTangent();
                output_tangent = ΔV, atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔV, ΔV_copy)
        end
        @testset "eig_vals" begin
            D, ΔD = ad_eig_vals_setup(A)
            ΔD_copy = deepcopy(ΔD)
            test_rrule(
                cr_copy_eig_vals, A, alg ⊢ NoTangent(); output_tangent = ΔD, atol, rtol
            )
            @test isequal(ΔD, ΔD_copy)
            test_rrule(
                config, eig_vals, A, alg ⊢ NoTangent();
                output_tangent = ΔD, atol, rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔD, ΔD_copy)
        end
        @testset "eig_trunc" begin
            for r in 1:4:m
                truncalg = TruncatedAlgorithm(alg, truncrank(r; by = abs))
                DV, DVtrunc, ΔDV, ΔDVtrunc = ad_eig_trunc_setup(A, truncalg)
                ot = (ΔDVtrunc..., zero(real(T)))
                ot_copy = deepcopy(ot)
                test_rrule(
                    cr_copy_eig_trunc, A, truncalg ⊢ NoTangent();
                    output_tangent = ot,
                    atol = atol, rtol = rtol
                )
                @test isequal(ot, ot_copy)
                ΔDVtrunc_copy = deepcopy(ΔDVtrunc)
                test_rrule(
                    cr_copy_eig_trunc_no_error, A, truncalg ⊢ NoTangent();
                    output_tangent = ΔDVtrunc, atol = atol, rtol = rtol
                )
                @test isequal(ΔDVtrunc, ΔDVtrunc_copy)
                ind = MatrixAlgebraKit.findtruncated(diagview(DV[1]), truncalg.trunc)
                Ddiag = diagview(DV[1])
                p = sortperm(Ddiag, by = abs, rev = true)
                if abs(Ddiag[p[r + 1]]) < abs(Ddiag[p[r]])
                    dA1 = MatrixAlgebraKit.eig_pullback!(zero(A), A, DV, ΔDVtrunc, ind)
                    dA2 = MatrixAlgebraKit.eig_trunc_pullback!(zero(A), A, DVtrunc, ΔDVtrunc)
                    @test isapprox(dA1, dA2; atol = atol, rtol = rtol)
                end
            end
            truncalg = TruncatedAlgorithm(alg, truncrank(5; by = real))
            DV, DVtrunc, ΔDV, ΔDVtrunc = ad_eig_trunc_setup(A, truncalg)
            ot = (ΔDVtrunc..., zero(real(T)))
            ot_copy = deepcopy(ot)
            test_rrule(
                cr_copy_eig_trunc, A, truncalg ⊢ NoTangent();
                output_tangent = ot,
                atol = atol, rtol = rtol
            )
            @test isequal(ot, ot_copy)
            ΔDVtrunc_copy = deepcopy(ΔDVtrunc)
            test_rrule(
                cr_copy_eig_trunc_no_error, A, truncalg ⊢ NoTangent();
                output_tangent = ΔDVtrunc, atol = atol, rtol = rtol
            )
            @test isequal(ΔDVtrunc, ΔDVtrunc_copy)
            @testset "empty truncation" begin
                truncalg = TruncatedAlgorithm(alg, truncrank(0))
                DV, DVtrunc, _, ΔDVtrunc = ad_eig_trunc_setup(A, truncalg)
                @test isempty(diagview(DVtrunc[1]))
                ind = MatrixAlgebraKit.findtruncated(diagview(DV[1]), truncalg.trunc)
                dA1 = MatrixAlgebraKit.eig_pullback!(zero(A), A, DV, ΔDVtrunc, ind)
                dA2 = MatrixAlgebraKit.eig_trunc_pullback!(zero(A), A, DVtrunc, ΔDVtrunc)
                @test iszero(dA1)
                @test iszero(dA2)
            end
        end
    end
end

function test_chainrules_eigh(
        T::Type, sz;
        atol::Real = 0, rtol::Real = precision(T),
        kwargs...
    )
    summary_str = testargs_summary(T, sz)
    return @testset "EIGH ChainRules AD rules $summary_str" begin
        A = make_eigh_matrix(T, sz)
        m = size(A, 1)
        config = Zygote.ZygoteRuleConfig()
        alg = MatrixAlgebraKit.default_eigh_algorithm(A)
        # copy_eigh_xxxx includes a projector onto the Hermitian part of the matrix
        @testset "eigh_full" begin
            DV, ΔDV = ad_eigh_full_setup(A)
            ΔD, ΔV = ΔDV
            ΔDV_copy = deepcopy(ΔDV)
            test_rrule(
                cr_copy_eigh_full, A, alg ⊢ NoTangent(); output_tangent = ΔDV, atol, rtol
            )
            @test isequal(ΔDV, ΔDV_copy)
            # eigh_full does not include a projector onto the Hermitian part of the matrix
            test_rrule(
                config, eigh_full ∘ Matrix ∘ Hermitian, A;
                output_tangent = ΔDV, atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔDV, ΔDV_copy)
            ΔD_copy = deepcopy(ΔD)
            test_rrule(
                config, first ∘ eigh_full ∘ Matrix ∘ Hermitian, A;
                output_tangent = ΔD, atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔD, ΔD_copy)
            ΔV_copy = deepcopy(ΔV)
            test_rrule(
                config, last ∘ eigh_full ∘ Matrix ∘ Hermitian, A;
                output_tangent = ΔV, atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔV, ΔV_copy)
        end
        @testset "eigh_vals" begin
            D, ΔD = ad_eigh_vals_setup(A)
            ΔD_copy = deepcopy(ΔD)
            test_rrule(
                cr_copy_eigh_vals, A, alg ⊢ NoTangent(); output_tangent = ΔD, atol, rtol
            )
            @test isequal(ΔD, ΔD_copy)
            test_rrule(
                config, eigh_vals ∘ Matrix ∘ Hermitian, A;
                output_tangent = ΔD, atol, rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔD, ΔD_copy)
        end
        @testset "eigh_trunc" begin
            eigh_trunc2(A; kwargs...) = eigh_trunc(Matrix(Hermitian(A)); kwargs...)
            eigh_trunc_no_error2(A; kwargs...) = eigh_trunc_no_error(Matrix(Hermitian(A)); kwargs...)
            for r in 1:4:m
                truncalg = TruncatedAlgorithm(alg, truncrank(r; by = abs))
                DV, DVtrunc, ΔDV, ΔDVtrunc = ad_eigh_trunc_setup(A, truncalg)
                ot = (ΔDVtrunc..., zero(real(T)))
                ot_copy = deepcopy(ot)
                test_rrule(
                    cr_copy_eigh_trunc, A, truncalg ⊢ NoTangent();
                    output_tangent = ot,
                    atol = atol, rtol = rtol
                )
                @test isequal(ot, ot_copy)
                ΔDVtrunc_copy = deepcopy(ΔDVtrunc)
                test_rrule(
                    cr_copy_eigh_trunc_no_error, A, truncalg ⊢ NoTangent();
                    output_tangent = ΔDVtrunc, atol = atol, rtol = rtol
                )
                @test isequal(ΔDVtrunc, ΔDVtrunc_copy)
                ind = MatrixAlgebraKit.findtruncated(diagview(DV[1]), truncalg.trunc)
                dA1 = MatrixAlgebraKit.eigh_pullback!(zero(A), A, DV, ΔDVtrunc, ind)
                dA2 = MatrixAlgebraKit.eigh_trunc_pullback!(zero(A), A, DVtrunc, ΔDVtrunc)
                @test isapprox(dA1, dA2; atol = atol, rtol = rtol)
                trunc = truncrank(r; by = real)
                ind = MatrixAlgebraKit.findtruncated(diagview(DV[1]), trunc)
                truncalg = TruncatedAlgorithm(alg, trunc)
                DV, DVtrunc, ΔDV, ΔDVtrunc = ad_eigh_trunc_setup(A, truncalg)
                ot = (ΔDVtrunc..., zero(real(T)))
                ot_copy = deepcopy(ot)
                test_rrule(
                    config, eigh_trunc2, A;
                    fkwargs = (; trunc = trunc),
                    output_tangent = ot,
                    atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
                )
                @test isequal(ot, ot_copy)
                ΔDVtrunc_copy = deepcopy(ΔDVtrunc)
                test_rrule(
                    config, eigh_trunc_no_error2, A;
                    fkwargs = (; trunc = trunc),
                    output_tangent = ΔDVtrunc,
                    atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
                )
                @test isequal(ΔDVtrunc, ΔDVtrunc_copy)
            end
            D, ΔD = ad_eigh_vals_setup(A / 2)
            truncalg = TruncatedAlgorithm(alg, trunctol(; atol = midgap_tol(eigh_vals(A))))
            DV, DVtrunc, ΔDV, ΔDVtrunc = ad_eigh_trunc_setup(A, truncalg)
            ind = MatrixAlgebraKit.findtruncated(diagview(DV[1]), truncalg.trunc)
            ot = (ΔDVtrunc..., zero(real(T)))
            ot_copy = deepcopy(ot)
            test_rrule(
                cr_copy_eigh_trunc, A, truncalg ⊢ NoTangent();
                output_tangent = ot,
                atol = atol, rtol = rtol
            )
            @test isequal(ot, ot_copy)
            ΔDVtrunc_copy = deepcopy(ΔDVtrunc)
            test_rrule(
                cr_copy_eigh_trunc_no_error, A, truncalg ⊢ NoTangent();
                output_tangent = ΔDVtrunc, atol = atol, rtol = rtol
            )
            @test isequal(ΔDVtrunc, ΔDVtrunc_copy)
            dA1 = MatrixAlgebraKit.eigh_pullback!(zero(A), A, DV, ΔDVtrunc, ind)
            dA2 = MatrixAlgebraKit.eigh_trunc_pullback!(zero(A), A, DVtrunc, ΔDVtrunc)
            @test isapprox(dA1, dA2; atol = atol, rtol = rtol)
            trunc = trunctol(; rtol = 1 / 2)
            truncalg = TruncatedAlgorithm(alg, trunc)
            DV, DVtrunc, ΔDV, ΔDVtrunc = ad_eigh_trunc_setup(A, truncalg)
            ind = MatrixAlgebraKit.findtruncated(diagview(DV[1]), truncalg.trunc)
            ot = (ΔDVtrunc..., zero(real(T)))
            ot_copy = deepcopy(ot)
            test_rrule(
                config, eigh_trunc2, A;
                fkwargs = (; trunc = trunc),
                output_tangent = ot,
                atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ot, ot_copy)
            ΔDVtrunc_copy = deepcopy(ΔDVtrunc)
            test_rrule(
                config, eigh_trunc_no_error2, A;
                fkwargs = (; trunc = trunc),
                output_tangent = ΔDVtrunc,
                atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔDVtrunc, ΔDVtrunc_copy)
            @testset "empty truncation" begin
                truncalg = TruncatedAlgorithm(alg, truncrank(0))
                DV, DVtrunc, _, ΔDVtrunc = ad_eigh_trunc_setup(A, truncalg)
                @test isempty(diagview(DVtrunc[1]))
                ind = MatrixAlgebraKit.findtruncated(diagview(DV[1]), truncalg.trunc)
                dA1 = MatrixAlgebraKit.eigh_pullback!(zero(A), A, DV, ΔDVtrunc, ind)
                dA2 = MatrixAlgebraKit.eigh_trunc_pullback!(zero(A), A, DVtrunc, ΔDVtrunc)
                @test iszero(dA1)
                @test iszero(dA2)
            end
        end
    end
end

function test_chainrules_svd(
        T::Type, sz;
        atol::Real = 0, rtol::Real = precision(T),
        kwargs...
    )
    summary_str = testargs_summary(T, sz)
    return @testset "SVD Chainrules AD rules $summary_str" begin
        A = instantiate_matrix(T, sz)
        minmn = min(size(A)...)
        config = Zygote.ZygoteRuleConfig()
        alg = MatrixAlgebraKit.default_svd_algorithm(A)
        @testset "svd_compact" begin
            USV, ΔUSVᴴ = ad_svd_compact_setup(A)
            ΔUSVᴴ_copy = deepcopy(ΔUSVᴴ)
            test_rrule(
                cr_copy_svd_compact, A, alg ⊢ NoTangent();
                output_tangent = ΔUSVᴴ, atol = atol, rtol = rtol
            )
            @test isequal(ΔUSVᴴ, ΔUSVᴴ_copy)
            test_rrule(
                config, svd_compact, A, alg ⊢ NoTangent();
                output_tangent = ΔUSVᴴ, atol = atol, rtol = rtol,
                rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔUSVᴴ, ΔUSVᴴ_copy)
        end
        @testset "svd_full" begin
            USV, ΔUSVᴴ = ad_svd_full_setup(A)
            ΔUSVᴴ_copy = deepcopy(ΔUSVᴴ)
            test_rrule(
                cr_copy_svd_full, A, alg ⊢ NoTangent();
                output_tangent = ΔUSVᴴ, atol = atol, rtol = rtol
            )
            @test isequal(ΔUSVᴴ, ΔUSVᴴ_copy)
            test_rrule(
                config, svd_full, A, alg ⊢ NoTangent();
                output_tangent = ΔUSVᴴ, atol = atol, rtol = rtol,
                rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔUSVᴴ, ΔUSVᴴ_copy)
        end
        @testset "svd_vals" begin
            S, ΔS = ad_svd_vals_setup(A)
            ΔS_copy = deepcopy(ΔS)
            test_rrule(
                cr_copy_svd_vals, A, alg ⊢ NoTangent();
                output_tangent = ΔS, atol, rtol
            )
            @test isequal(ΔS, ΔS_copy)
            test_rrule(
                config, svd_vals, A, alg ⊢ NoTangent();
                output_tangent = ΔS, atol, rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔS, ΔS_copy)
        end
        @testset "svd_trunc" begin
            @testset for r in 1:4:minmn
                truncalg = TruncatedAlgorithm(alg, truncrank(r))
                USVᴴ, _, ΔUSVᴴ, ΔUSVᴴtrunc = ad_svd_trunc_setup(A, truncalg)
                ot = (ΔUSVᴴtrunc..., zero(real(T)))
                ot_copy = deepcopy(ot)
                test_rrule(
                    cr_copy_svd_trunc, A, truncalg ⊢ NoTangent();
                    output_tangent = ot,
                    atol = atol, rtol = rtol
                )
                @test isequal(ot, ot_copy)
                ΔUSVᴴtrunc_copy = deepcopy(ΔUSVᴴtrunc)
                test_rrule(
                    cr_copy_svd_trunc_no_error, A, truncalg ⊢ NoTangent();
                    output_tangent = ΔUSVᴴtrunc,
                    atol = atol, rtol = rtol
                )
                @test isequal(ΔUSVᴴtrunc, ΔUSVᴴtrunc_copy)
                U, S, Vᴴ = USVᴴ
                ind = MatrixAlgebraKit.findtruncated(diagview(S), truncalg.trunc)
                Strunc = Diagonal(diagview(S)[ind])
                Utrunc = U[:, ind]
                Vᴴtrunc = Vᴴ[ind, :]
                dA1 = MatrixAlgebraKit.svd_pullback!(zero(A), A, USVᴴ, ΔUSVᴴtrunc, ind)
                dA2 = MatrixAlgebraKit.svd_trunc_pullback!(zero(A), A, (Utrunc, Strunc, Vᴴtrunc), ΔUSVᴴtrunc)
                ind = MatrixAlgebraKit.findtruncated(diagview(S), truncalg.trunc)
                @test isapprox(dA1, dA2; atol = atol, rtol = rtol)
                trunc = truncrank(r)
                ind = MatrixAlgebraKit.findtruncated(diagview(S), trunc)
                ot = (ΔUSVᴴtrunc..., zero(real(T)))
                ot_copy = deepcopy(ot)
                test_rrule(
                    config, svd_trunc, A;
                    fkwargs = (; trunc = trunc),
                    output_tangent = ot,
                    atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
                )
                @test isequal(ot, ot_copy)
                ΔUSVᴴtrunc_copy = deepcopy(ΔUSVᴴtrunc)
                test_rrule(
                    config, svd_trunc_no_error, A;
                    fkwargs = (; trunc = trunc),
                    output_tangent = ΔUSVᴴtrunc,
                    atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
                )
                @test isequal(ΔUSVᴴtrunc, ΔUSVᴴtrunc_copy)
            end
            S, ΔS = ad_svd_vals_setup(A)
            truncalg = TruncatedAlgorithm(alg, trunctol(atol = midgap_tol(S)))
            USVᴴ, _, ΔUSVᴴ, ΔUSVᴴtrunc = ad_svd_trunc_setup(A, truncalg)
            ot = (ΔUSVᴴtrunc..., zero(real(T)))
            ot_copy = deepcopy(ot)
            test_rrule(
                cr_copy_svd_trunc, A, truncalg ⊢ NoTangent();
                output_tangent = ot,
                atol = atol, rtol = rtol
            )
            @test isequal(ot, ot_copy)
            ΔUSVᴴtrunc_copy = deepcopy(ΔUSVᴴtrunc)
            test_rrule(
                cr_copy_svd_trunc_no_error, A, truncalg ⊢ NoTangent();
                output_tangent = ΔUSVᴴtrunc, atol = atol, rtol = rtol
            )
            @test isequal(ΔUSVᴴtrunc, ΔUSVᴴtrunc_copy)
            U, S, Vᴴ = USVᴴ
            ind = MatrixAlgebraKit.findtruncated(diagview(S), truncalg.trunc)
            Strunc = Diagonal(diagview(S)[ind])
            Utrunc = U[:, ind]
            Vᴴtrunc = Vᴴ[ind, :]
            dA1 = MatrixAlgebraKit.svd_pullback!(zero(A), A, USVᴴ, ΔUSVᴴtrunc, ind)
            dA2 = MatrixAlgebraKit.svd_trunc_pullback!(zero(A), A, (Utrunc, Strunc, Vᴴtrunc), ΔUSVᴴtrunc)
            @test isapprox(dA1, dA2; atol = atol, rtol = rtol)
            trunc = truncalg.trunc
            ind = MatrixAlgebraKit.findtruncated(diagview(S), trunc)
            ot = (ΔUSVᴴtrunc..., zero(real(T)))
            ot_copy = deepcopy(ot)
            test_rrule(
                config, svd_trunc, A;
                fkwargs = (; trunc = trunc),
                output_tangent = ot,
                atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ot, ot_copy)
            ΔUSVᴴtrunc_copy = deepcopy(ΔUSVᴴtrunc)
            test_rrule(
                config, svd_trunc_no_error, A;
                fkwargs = (; trunc = trunc),
                output_tangent = ΔUSVᴴtrunc,
                atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔUSVᴴtrunc, ΔUSVᴴtrunc_copy)
            @testset "empty truncation / zero rank" begin
                truncalg = TruncatedAlgorithm(alg, truncrank(0))
                USVᴴ, USVᴴtrunc, _, ΔUSVᴴtrunc = ad_svd_trunc_setup(A, truncalg)
                @test isempty(diagview(USVᴴtrunc[2]))
                ind = MatrixAlgebraKit.findtruncated(diagview(USVᴴ[2]), truncalg.trunc)
                dA1 = MatrixAlgebraKit.svd_pullback!(zero(A), A, USVᴴ, ΔUSVᴴtrunc, ind)
                dA2 = MatrixAlgebraKit.svd_trunc_pullback!(zero(A), A, USVᴴtrunc, ΔUSVᴴtrunc)
                @test iszero(dA1)
                @test iszero(dA2)
                # svd_pullback! short-circuits when every singular value is below rank_atol
                _, ΔUSVᴴ = ad_svd_compact_setup(A)
                huge_atol = 2 * maximum(diagview(USVᴴ[2]))
                dA3 = MatrixAlgebraKit.svd_pullback!(
                    zero(A), A, USVᴴ, ΔUSVᴴ; rank_atol = huge_atol
                )
                @test iszero(dA3)
            end
        end
    end
end

function test_chainrules_polar(
        T::Type, sz;
        atol::Real = 0, rtol::Real = precision(T),
        kwargs...
    )
    summary_str = testargs_summary(T, sz)
    return @testset "Polar Chainrules AD rules $summary_str" begin
        A = instantiate_matrix(T, sz)
        m, n = size(A)
        config = Zygote.ZygoteRuleConfig()
        alg = MatrixAlgebraKit.default_polar_algorithm(A)
        @testset "left_polar" begin
            if m >= n
                _, ΔWP = ad_left_polar_setup(A)
                ΔWP_copy = deepcopy(ΔWP)
                test_rrule(
                    cr_copy_left_polar, A, alg ⊢ NoTangent();
                    output_tangent = ΔWP, atol = atol, rtol = rtol
                )
                @test isequal(ΔWP, ΔWP_copy)
                test_rrule(
                    config, left_polar, A, alg ⊢ NoTangent();
                    output_tangent = ΔWP,
                    atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
                )
                @test isequal(ΔWP, ΔWP_copy)
            end
        end
        @testset "right_polar" begin
            if m <= n
                _, ΔPWᴴ = ad_right_polar_setup(A)
                ΔPWᴴ_copy = deepcopy(ΔPWᴴ)
                test_rrule(
                    cr_copy_right_polar, A, alg ⊢ NoTangent();
                    output_tangent = ΔPWᴴ, atol = atol, rtol = rtol
                )
                @test isequal(ΔPWᴴ, ΔPWᴴ_copy)
                test_rrule(
                    config, right_polar, A, alg ⊢ NoTangent();
                    output_tangent = ΔPWᴴ,
                    atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
                )
                @test isequal(ΔPWᴴ, ΔPWᴴ_copy)
            end
        end
    end
end

function test_chainrules_orthnull(
        T::Type, sz;
        atol::Real = 0, rtol::Real = precision(T),
        kwargs...
    )
    summary_str = testargs_summary(T, sz)
    return @testset "Orthnull Chainrules AD rules $summary_str" begin
        A = instantiate_matrix(T, sz)
        m, n = size(A)
        config = Zygote.ZygoteRuleConfig()
        N, ΔN = ad_left_null_setup(A)
        Nᴴ, ΔNᴴ = ad_right_null_setup(A)
        _, ΔVC = ad_left_orth_setup(A)
        ΔVC_copy = deepcopy(ΔVC)
        test_rrule(
            config, left_orth, A;
            output_tangent = ΔVC,
            atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
        )
        @test isequal(ΔVC, ΔVC_copy)
        test_rrule(
            config, left_orth, A;
            fkwargs = (; alg = :qr), output_tangent = ΔVC,
            atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
        )
        @test isequal(ΔVC, ΔVC_copy)
        if m >= n
            test_rrule(
                config, left_orth, A;
                fkwargs = (; alg = :polar), output_tangent = ΔVC,
                atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔVC, ΔVC_copy)
        end
        ΔN_copy = deepcopy(ΔN)
        test_rrule(
            config, left_null, A;
            fkwargs = (; alg = :qr), output_tangent = ΔN, atol = atol, rtol = rtol,
            rrule_f = rrule_via_ad, check_inferred = false
        )
        @test isequal(ΔN, ΔN_copy)

        _, ΔCVᴴ = ad_right_orth_setup(A)
        ΔCVᴴ_copy = deepcopy(ΔCVᴴ)
        test_rrule(
            config, right_orth, A;
            output_tangent = ΔCVᴴ,
            atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
        )
        @test isequal(ΔCVᴴ, ΔCVᴴ_copy)
        test_rrule(
            config, right_orth, A; fkwargs = (; alg = :lq),
            output_tangent = ΔCVᴴ,
            atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
        )
        @test isequal(ΔCVᴴ, ΔCVᴴ_copy)
        if m <= n
            test_rrule(
                config, right_orth, A; fkwargs = (; alg = :polar),
                output_tangent = ΔCVᴴ,
                atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
            )
            @test isequal(ΔCVᴴ, ΔCVᴴ_copy)
        end
        ΔNᴴ_copy = deepcopy(ΔNᴴ)
        test_rrule(
            config, right_null, A;
            fkwargs = (; alg = :lq), output_tangent = ΔNᴴ,
            atol = atol, rtol = rtol, rrule_f = rrule_via_ad, check_inferred = false
        )
        @test isequal(ΔNᴴ, ΔNᴴ_copy)
    end
end

function test_chainrules_projections(
        T::Type, sz;
        atol::Real = 0, rtol::Real = precision(T),
        kwargs...
    )
    summary_str = testargs_summary(T, sz)
    return @testset "Projections Chainrules AD rules $summary_str" begin
        A = instantiate_matrix(T, sz)
        m, n = size(A)
        if m == n
            @testset "project_hermitian" begin
                alg = MatrixAlgebraKit.default_hermitian_algorithm(A)
                Δ = randn!(similar(A))
                Δ_copy = deepcopy(Δ)
                test_rrule(project_hermitian, A, alg; output_tangent = Δ, atol, rtol)
                @test isequal(Δ, Δ_copy)
            end
            @testset "project_antihermitian" begin
                alg = MatrixAlgebraKit.default_hermitian_algorithm(A)
                Δ = randn!(similar(A))
                Δ_copy = deepcopy(Δ)
                test_rrule(project_antihermitian, A, alg; output_tangent = Δ, atol, rtol)
                @test isequal(Δ, Δ_copy)
            end
        end
    end
end

function test_chainrules_power()
    return @testset "Power ChainRules AD rules" begin
        @testset "Diagonal power rule" begin
            D = Diagonal([4.0, 4.0, 1.0e-16])
            G = [2.0 3 0; 1 4 0; 0 0 1]
            for p in (0.5, -0.25, 0.7)
                R, back = rrule(power, D, p; rtol = 1.0e-8)
                _, dD, dp = back(@thunk G)
                @test dD isa Diagonal
                @test dD ≈ Diagonal(diag(G) .* p .* diag(R) ./ diag(D))
                @test unthunk(dp) ≈ dot(diag(G), diag(R) .* log.(diag(D)))
                @test back(2G)[2] ≈ 2dD
                @test back(ZeroTangent())[2] isa AbstractZero
                @test only(Zygote.gradient(A -> dot(G, power(A, p; rtol = 1.0e-8)), D)) ≈ dD
            end

            A = Diagonal([1.0 + im, 2.0 - im])
            R, back = rrule(power, A, 0.5)
            W = Diagonal([1.0im, 2.0])
            _, dA, dp = back(W)
            @test dA ≈ W * inv(2R')
            @test unthunk(dp) ≈ real(dot(W, R * log(A)))
            @test rrule(power, D, 1)[2](one(D))[3] isa NoTangent
        end

        @testset "Explicit power algorithms" begin
            D = Diagonal([4.0, 0.25])
            G = one(D)
            for alg in (DefaultAlgorithm(; rtol = 0.125), DiagonalAlgorithm(; atol = 0.5))
                _, back = rrule(power, D, -1.0, alg)
                _, dD, dp, dalg = back(G)
                @test dalg isa NoTangent
                @test dD ≈ Diagonal([-1 / 16, 0.0])
                @test unthunk(dp) ≈ log(4) / 4
                @test only(Zygote.gradient(A -> dot(G, power(A, -1.0, alg)), D)) ≈ dD
                @test only(Zygote.gradient(A -> dot(G, power(A, -1.0; alg)), D)) ≈ dD
                @test unthunk(rrule(power, D, 0.0; alg)[2](G)[3]) isa ChainRulesCore.NotImplemented
            end
        end

        @testset "Exponent at zero" begin
            D = Diagonal([0.25])
            _, back = rrule(power, D, 0.0)
            @test unthunk(back(one(D))[3]) ≈ log(0.25)
            for (A, atol) in ((D, 0.5), (zero(D), nothing))
                _, back = rrule(power, A, 0.0; atol)
                _, dD, dp = back(one(A))
                @test iszero(dD)
                @test unthunk(dp) isa ChainRulesCore.NotImplemented
            end
        end
    end
end
