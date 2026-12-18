using TestExtras
using LinearAlgebra: Hermitian, SingularException, dot
using MatrixAlgebraKit: power_pushforward!, power_pullback!

const power_roots = (1 // 2, -1 // 2, 0.25, -0.25)

function test_power(T::Type)
    return @testset "power ($T)" begin
        exponents = (0, 1, -1, power_roots..., 2, -3, 1 // 3, -1 // 3, 0.7, nextfloat(0.5))
        @testset "Diagonal powers" begin
            d = T[0.25, 2, 2]
            D = Diagonal(copy(d))
            for p in exponents
                R = @testinferred power(D, p)
                @test R isa Diagonal{T}
                @test diagview(R) ≈ T.(d .^ p)
                @test diagview(R) !== diagview(D)
            end
            # Exercise the shared mutation contract once per storage type.
            A, out = copy(D), similar(D)
            @test power!(D, 0.5, out) === out
            @test diagview(D) == d
            @test power!(A, 0.5) === A
            @test A ≈ out
            @test power!(A, 2, A) === A
            @test A ≈ D
        end

        @testset "Power derivatives" begin
            x = T <: Real ? T(2) : T(2 + im)
            D = Diagonal(T[x, x, 4])
            H, G = instantiate_matrix(T, (3, 3)), instantiate_matrix(T, (3, 3))
            for p in exponents
                R = power(D, p)
                dR = @testinferred power_pushforward!(H, D, R, similar(H), p)
                dA = @testinferred power_pullback!(zero(G), D, R, G, p)
                @test dR[1, 2] ≈ T(p * x^(p - 1)) * H[1, 2]
                @test real(dot(G, dR)) ≈ real(dot(dA, H)) atol = 50eps(real(T)) * norm(dR) * norm(G)
                @test power_pullback!(copy(H), D, R, G, p) ≈ H + dA
                dD = @testinferred power_pullback!(zero(D), D, R, G, p)
                @test dD ≈ Diagonal(dA)
                @test power_pushforward!(Diagonal(H), D, R, copy(G), p) ≈ Diagonal(dR)
                if p in power_roots
                    n = Int(inv(abs(p)))
                    expected = p < 0 ? -inv(D) * H * inv(D) : H
                    @test sum(R^k * dR * R^(n - 1 - k) for k in 0:(n - 1)) ≈ expected
                end
            end
            @test_throws ArgumentError power_pushforward!(H, D, D, similar(D), 1)
            @test_throws ArgumentError power_pullback!(G, D, D, G, 1)
            @test_throws ArgumentError power_pullback!(Diagonal(view(diagview(D), :)), D, D, G, 1)
        end
    end
end

function test_power_edge_cases()
    return @testset "Power edge cases" begin
        @testset "Power buffers and domain" begin
            D = Diagonal([1.0, 4.0])
            @test power(Diagonal([1, 4]), 0.5) == Diagonal([1.0, 2.0])
            @test power!(Diagonal([1, 4]), -2, similar(D)) == Diagonal([1.0, 1 / 16])
            @test power(Diagonal([-2.0]), 3.0) == Diagonal([-8.0])
            @test_throws DomainError power(Diagonal([-1.0]), 0.5)
            @test_throws DimensionMismatch power!(D, 1, Diagonal([0.0]))
            @test_throws ArgumentError power!(D, 1, Diagonal(zeros(Float32, 2)))
            v = [1.0, 2.0, 3.0]
            @test_throws ArgumentError power!(Diagonal(view(v, 1:2)), 2, Diagonal(view(v, 2:3)))
            for A in (Matrix(D), ones(2, 2))
                @test_throws MethodError power(A, 2)
                @test_throws MethodError power!(A, 2)
                @test_throws MethodError power!(A, 2, D)
                @test_throws MethodError power!(D, 2, A)
                @test_throws MethodError power_pullback!(copy(A), D, A, A, 2)
                @test_throws MethodError power_pushforward!(A, A, D, copy(A), 2)
            end
            @test D == Diagonal([1.0, 4.0])
        end

        @testset "Support of negative powers" begin
            D = Diagonal([4.0, 1.0, 0.5, 0.0])
            @test MatrixAlgebraKit.default_power_algorithm(D) isa DiagonalAlgorithm
            alg = DefaultAlgorithm(; rtol = 0.25)
            @test power(D, -1, alg) == Diagonal([0.25, 1, 0, 0])
            @test power!(D, -1, similar(D); alg) == power(D, -1; rtol = 0.25)
            @test_throws SingularException power(D, -1)
            @test_throws ArgumentError power(D, -1; atol = -1)
            @test_throws ArgumentError power(D, -1; rtol = Inf)
            @test power(D, -1; rtol = 0) == Diagonal([0.25, 1, 2, 0])
            @test iszero(power(zero(D), -1; rtol = 0.25))
            @test isempty(power(Diagonal(Float64[]), -1; rtol = 0.25))
            for p in (-1, -0.5, -1 // 4, -0.7)
                R = Diagonal([4.0^p, 1, 0, 0])
                @test power(D, p; atol = 1) ≈ R
                @test power!(copy(D), p; rtol = 0.25) ≈ R
                out = @testinferred power!(D, p, similar(D); rtol = 0.1, atol = 1)
                @test out ≈ R
            end
            for p in (0.5, 0.25)
                A = Diagonal([1.0e-16, 1.0])
                R = power(A, p; rtol = 1.0e-8)
                @test R == power(A, p)
                expected = p * 1.0e-16^(p - 1)
                @test power_pushforward!(one(A), A, R, similar(A), p)[1, 1] ≈ expected
                @test power_pullback!(zero(A), A, R, one(A), p)[1, 1] ≈ expected
                @test_throws DomainError power_pullback!(zero(D), D, power(D, p), one(D), p)
            end
        end

        @testset "Divided differences" begin
            G = ones(2, 2)
            Z = Diagonal(zeros(2))
            for p in (0, 1)
                @test power_pushforward!(G, Z, power(Z, p), similar(G), p) == p * G
            end
            # Check both subtraction orders against a high-precision reference.
            for d in (UInt[1, 2], [2.0, nextfloat(2.0)])
                D = Diagonal(d)
                x, y = BigFloat.(d)
                for p in (2, 1.0e-17, 0.7, power_roots...)
                    slope = Float64((y^p - x^p) / (y - x))
                    dR = power_pushforward!(G, D, power(D, p), similar(G), p)
                    @test dR[1, 2] ≈ slope
                    @test dR[2, 1] ≈ slope
                end
            end
        end

        @testset "Full power derivative against a dense reference" begin
            D = Diagonal([2.0, 2.0, 3.0])
            H = [0.0 1 2; 1 0 3; 2 3 0]
            h = cbrt(eps())
            for p in (0.25, -0.5, 0.7)
                dR = power_pushforward!(H, D, power(D, p), similar(H), p)
                fd = (Hermitian(D + h * H)^p - Hermitian(D - h * H)^p) / (2h)
                @test dR ≈ fd
            end
            A = Diagonal([1.0, 1.0e-8])
            G = ones(2, 2)
            for (R, slope) in ((power(A, -1), -1.0e16), (power(A, -1; rtol = 1.0e-6), 0.0))
                @test power_pushforward!(G, A, R, similar(G), -1)[2, 2] ≈ slope
                @test power_pullback!(zero(G), A, R, G, -1)[2, 2] ≈ slope
            end
            B = Diagonal([1.0e8])
            @test power_pullback!(zero(B), B, power(B, -1; atol = 1.0e-6), one(B), -1)[1, 1] ≈ -1.0e-16
            C = Diagonal([3.0])
            @test power_pushforward!(one(C), C, power(C, -16), similar(C), -16)[1, 1] ≈ -16 * 3.0^-17
        end
    end
end

function test_power_mixed_support(device::Type)
    return @testset "Mixed support on $device" begin
        D = Diagonal(device(Float32[1, 1, 1.0e-16, 0]))
        R = power(D, -0.5f0; rtol = 1.0f-6)
        G = device(ones(Float32, 4, 4))
        L = Float32[-0.5 -0.5 1 1; -0.5 -0.5 1 1; 1 1 0 0; 1 1 0 0]
        @test Array(diagview(R)) ≈ Float32[1, 1, 0, 0]
        @test Array(power_pushforward!(G, D, R, similar(G), -0.5f0)) ≈ L
        @test Array(power_pullback!(zero(G), D, R, G, -0.5f0)) ≈ L
        seed = Diagonal(device(ones(Float32, 4)))
        @test Array(power_pullback!(copy(G), D, R, seed, -0.5f0)) ≈ Array(G) + Diagonal(L)
    end
end
