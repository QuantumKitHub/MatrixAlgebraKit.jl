using MatrixAlgebraKit: remove_svd_gauge_dependence!,
    remove_eig_gauge_dependence!, remove_eigh_gauge_dependence!,
    remove_qr_gauge_dependence!, remove_qr_null_gauge_dependence!,
    remove_lq_gauge_dependence!, remove_lq_null_gauge_dependence!,
    remove_left_null_gauge_dependence!, remove_right_null_gauge_dependence!

structured_randn!(A::AbstractMatrix) = randn!(A)
structured_randn!(A::Diagonal) = (randn!(diagview(A)); return A)

"""
    call_and_zero!(f!, A, alg)

Helper for testing in-place Mooncake rules.
Calls `f!(A, alg)`, followed by zeroing out `A` and returns the output of `f!`.
This allows `Mooncake.TestUtils.test_rule` to verify the reverse rule of `f!` through finite differences,
without counting the contributions of `A`, as this is used solely as scratch space.
"""
function call_and_zero!(f!, A, alg)
    F′ = f!(A, alg)
    MatrixAlgebraKit.zero!(A)
    return F′
end

is_cpu(A) = typeof(parent(A)) <: Array

"""
    project_hermitian_inplace!(A, alg)

Wrapper for `project_hermitian!(A, A, alg)`, invoked this way
to avoid Enzyme's finite differences comparison getting confused.
"""
project_hermitian_inplace!(A, alg) = project_hermitian!(A, A, alg)

"""
    project_antihermitian_inplace!(A, alg)

Wrapper for `project_hermitian!(A, A, alg)`, invoked this way
to avoid Enzyme's finite differences comparison getting confused.
"""
project_antihermitian_inplace!(A, alg) = project_antihermitian!(A, A, alg)


enzyme_fdm(T) = eltype(T) <: Union{Float32, ComplexF32} ? EnzymeTestUtils.FiniteDifferences.central_fdm(5, 1, max_range = 1.0e-2) : EnzymeTestUtils.FiniteDifferences.central_fdm(5, 1)
const rank_deficient_fdm = EnzymeTestUtils.FiniteDifferences.central_fdm(5, 1, max_range = 1.0e-4)

"""
    eigh_wrapper(f, A, alg)

Wrapper that symmetrizes `A` before calling `f(A, alg)`. Used to test Hermitian
eigendecomposition rules on a general matrix by first projecting onto the Hermitian subspace.
"""
eigh_wrapper(f, A, alg) = f(project_hermitian(A), alg)

"""
    eigh!_wrapper(f!, A, alg)

Wrapper that symmetrizes `A` in-place before calling `f!(A, alg)`, then zeros `A`. Used to
test in-place Hermitian eigendecomposition rules via Mooncake's non-primitive AD path.
"""
eigh!_wrapper(f!, A, alg) = (F = f!(project_hermitian!(A), alg); MatrixAlgebraKit.zero!(A); F)

"""
    eig_vals_wrapper(f, A, alg)

Wrapper that sorts the eigenvalues returned by `f(A, alg)` by modulus and then by imaginary part.
LAPACK's ordering of the eigenvalues can change discontinuously under small perturbations of
`A`, which breaks finite-difference checks. The ordering imposed here is smooth for matrices
built with `make_eig_matrix`, whose eigenvalues have distinct moduli up to conjugate pairs.
"""
eig_vals_wrapper(f, A, alg) = sort_eigvals(f(A, alg))

"""
    eig_vals!_wrapper(f!, A, alg)

In-place variant of [`eig_vals_wrapper`](@ref), which zeros `A` after calling `f!`.
"""
eig_vals!_wrapper(f!, A, alg) = sort_eigvals(call_and_zero!(f!, A, alg))

"""
    eig_trunc_wrapper(f, A, alg)

Wrapper that sorts the eigenpairs returned by `f(A, alg)` (`(D, V)` or `(D, V, ϵ)`) by
modulus and then by imaginary part of the eigenvalues. Truncation by value keeps the retained
eigenpairs in LAPACK's ordering, which can change discontinuously under small perturbations
of `A` and breaks finite-difference checks; see [`eig_vals_wrapper`](@ref).
"""
eig_trunc_wrapper(f, A, alg) = sort_eig_trunc(f(A, alg))

"""
    eig_trunc!_wrapper(f!, A, alg)

In-place variant of [`eig_trunc_wrapper`](@ref), which zeros `A` after calling `f!`.
"""
eig_trunc!_wrapper(f!, A, alg) = sort_eig_trunc(call_and_zero!(f!, A, alg))

# sortperm is used here because Mooncake CAN differentiate that on CUDA,
# but CANNOT differentiate sort
eigvals_sortperm(D) = sortperm(collect(D); by = λ -> (abs(λ), imag(λ)))
sort_eigvals(D) = D[eigvals_sortperm(D)]

# reorder `(D, V, rest...)` (or its tangent) by the permutation `p` of the eigenvalues
permute_eigpairs(DV, p) = (Diagonal(diagview(DV[1])[p]), permute_columns(DV[2], p), Base.tail(Base.tail(DV))...)

# equivalent to `V[:, p]`, but written with linear indexing because Mooncake CAN differentiate
# that on CUDA, but CANNOT differentiate `V[:, p]`
function permute_columns(V, p)
    m = size(V, 1)
    lin = vec((1:m) .+ m .* (p' .- 1))
    return reshape(vec(V)[lin], m, length(p))
end
sort_eig_trunc(DV) = permute_eigpairs(DV, eigvals_sortperm(diagview(DV[1])))

"""
    qr_gauge_invariant_wrapper(f, A, alg, r)

Wrapper that calls `Q, R = f(A, alg)` and returns only the parts of the decomposition that
are differentiable functions of `A` if `A` has rank `r`: the first `r` columns of `Q`, the
first `r` rows of `R`, and the projector onto the extra columns of `Q` (for `qr_full`).
Used to test forward-mode QR rules with finite differences, which cannot be restricted to
the gauge-invariant subspace through an `output_tangent`.
"""
qr_gauge_invariant_wrapper(f, A, alg, r) = qr_gauge_invariant_part(f(A, alg), r)

"""
    qr!_gauge_invariant_wrapper(f!, A, alg, r)

In-place variant of [`qr_gauge_invariant_wrapper`](@ref), which zeros `A` after calling `f!`.
"""
qr!_gauge_invariant_wrapper(f!, A, alg, r) = qr_gauge_invariant_part(call_and_zero!(f!, A, alg), r)

function qr_gauge_invariant_part((Q, R), r)
    minmn = min(size(Q, 1), size(R, 2))
    Q₃ = Q[:, (minmn + 1):end]
    return Q[:, 1:r], R[1:r, :], Q₃ * Q₃'
end

"""
    qr_null_gauge_invariant_wrapper(f, A, alg)

Wrapper that calls `N = f(A, alg)` and returns the projector `N * N'` onto the nullspace,
which, unlike `N` itself, is a differentiable function of `A`.
"""
qr_null_gauge_invariant_wrapper(f, A, alg) = (N = f(A, alg); N * N')

"""
    qr_null!_gauge_invariant_wrapper(f!, A, alg)

In-place variant of [`qr_null_gauge_invariant_wrapper`](@ref), which zeros `A` after calling `f!`.
"""
qr_null!_gauge_invariant_wrapper(f!, A, alg) = (N = call_and_zero!(f!, A, alg); N * N')

"""
    lq_gauge_invariant_wrapper(f, A, alg, r)

Wrapper that calls `L, Q = f(A, alg)` and returns only the parts of the decomposition that
are differentiable functions of `A` if `A` has rank `r`: the first `r` columns of `L`, the
first `r` rows of `Q`, and the projector onto the extra rows of `Q` (for `lq_full`).
Used to test forward-mode LQ rules with finite differences, which cannot be restricted to
the gauge-invariant subspace through an `output_tangent`.
"""
lq_gauge_invariant_wrapper(f, A, alg, r) = lq_gauge_invariant_part(f(A, alg), r)

"""
    lq!_gauge_invariant_wrapper(f!, A, alg, r)

In-place variant of [`lq_gauge_invariant_wrapper`](@ref), which zeros `A` after calling `f!`.
"""
lq!_gauge_invariant_wrapper(f!, A, alg, r) = lq_gauge_invariant_part(call_and_zero!(f!, A, alg), r)

function lq_gauge_invariant_part((L, Q), r)
    minmn = min(size(L, 1), size(Q, 2))
    Q₃ = Q[(minmn + 1):end, :]
    return L[:, 1:r], Q[1:r, :], Q₃' * Q₃
end

"""
    lq_null_gauge_invariant_wrapper(f, A, alg)

Wrapper that calls `Nᴴ = f(A, alg)` and returns the projector `Nᴴ' * Nᴴ` onto the nullspace,
which, unlike `Nᴴ` itself, is a differentiable function of `A`.
"""
lq_null_gauge_invariant_wrapper(f, A, alg) = (Nᴴ = f(A, alg); Nᴴ' * Nᴴ)

"""
    lq_null!_gauge_invariant_wrapper(f!, A, alg)

In-place variant of [`lq_null_gauge_invariant_wrapper`](@ref), which zeros `A` after calling `f!`.
"""
lq_null!_gauge_invariant_wrapper(f!, A, alg) = (Nᴴ = call_and_zero!(f!, A, alg); Nᴴ' * Nᴴ)

function stabilize_eigvals!(D::AbstractVector)
    absD = collect(abs.(D))
    p = invperm(sortperm(collect(absD))) # rank of abs(D)
    # account for exact degeneracies in absolute value when having complex conjugate pairs
    for i in 1:(length(D) - 1)
        if absD[i] == absD[i + 1] # conjugate pairs will appear sequentially
            p[p .>= p[i + 1]] .-= 1 # lower the rank of all higher ones
        end
    end
    n = maximum(p)
    # rescale eigenvalues so that they lie on distinct radii in the complex plane
    # that are chosen randomly in non-overlapping intervals [10 * k/n, 10 * (k+0.5)/n)] for k=1,...,n
    radii = 10 .* ((1:n) .+ rand(rng, real(eltype(D)), n) ./ 2) ./ n
    hD = sign.(collect(D)) .* radii[p]
    copyto!(D, hD)
    return D
end
"""
    midgap_tol(vals)

Return a truncation tolerance halfway across the widest gap between consecutive values of
`abs.(vals)`, restricted to the middle half so that truncation keeps a nontrivial subset.
This keeps the number of retained values fixed under the perturbations used by
finite-difference checks.
"""
function midgap_tol(vals)
    s = sort!(collect(abs.(vals)))
    n = length(s)
    gaps = (max(1, n ÷ 4)):(min(n - 1, (3n) ÷ 4))
    _, i = findmax(i -> s[i + 1] - s[i], gaps)
    return (s[gaps[i]] + s[gaps[i] + 1]) / 2
end

function make_eig_matrix(T, sz)
    A = instantiate_matrix(T, sz)
    D, V = eig_full(A)
    stabilize_eigvals!(diagview(D))
    Ac = V * D * inv(V)
    Af = (eltype(T) <: Real) ? real(Ac) : Ac
    if T <: Diagonal
        copyto!(diagview(A), diagview(Af))
    else
        copyto!(A, Af)
    end
    return A
end
function make_eigh_matrix(T, sz)
    A = project_hermitian!(instantiate_matrix(T, sz))
    D, V = eigh_full(A)
    stabilize_eigvals!(diagview(D))
    return project_hermitian!(V * D * V')
end

function ad_qr_compact_setup(A)
    QR = qr_compact(A)
    ΔQR = structured_randn!.(similar.(QR))
    remove_qr_gauge_dependence!(ΔQR..., A, QR...)
    return QR, ΔQR
end

function ad_qr_null_setup(A)
    N = qr_null(A)
    ΔN = structured_randn!(similar(N))
    remove_qr_null_gauge_dependence!(ΔN, A, N)
    return N, ΔN
end

function ad_qr_full_setup(A)
    QR = qr_full(A)
    ΔQR = structured_randn!.(similar.(QR))
    remove_qr_gauge_dependence!(ΔQR..., A, QR...)
    return QR, ΔQR
end

function ad_lq_compact_setup(A)
    LQ = lq_compact(A)
    ΔLQ = structured_randn!.(similar.(LQ))
    remove_lq_gauge_dependence!(ΔLQ..., A, LQ...)
    return LQ, ΔLQ
end

function ad_lq_null_setup(A)
    Nᴴ = lq_null(A)
    ΔNᴴ = structured_randn!(similar(Nᴴ))
    remove_lq_null_gauge_dependence!(ΔNᴴ, A, Nᴴ)
    return Nᴴ, ΔNᴴ
end

function ad_lq_full_setup(A)
    LQ = lq_full(A)
    ΔLQ = structured_randn!.(similar.(LQ))
    remove_lq_gauge_dependence!(ΔLQ..., A, LQ...)
    return LQ, ΔLQ
end

function ad_eig_full_setup(A)
    D, V = eig_full(A)
    ΔD, ΔV = structured_randn!.(similar.((D, V)))
    ΔV = remove_eig_gauge_dependence!(ΔV, D, V)
    return (D, V), (ΔD, ΔV)
end

function ad_eig_vals_setup(A)
    D = eig_vals(A)
    ΔD = randn!(similar(D))
    return D, ΔD
end

function ad_eig_trunc_setup(A, truncalg)
    DV, ΔDV = ad_eig_full_setup(A)
    ind = MatrixAlgebraKit.findtruncated(diagview(DV[1]), truncalg.trunc)
    Dtrunc = Diagonal(diagview(DV[1])[ind])
    Vtrunc = DV[2][:, ind]
    ΔDtrunc = Diagonal(diagview(ΔDV[1])[ind])
    ΔVtrunc = ΔDV[2][:, ind]
    return DV, (Dtrunc, Vtrunc), ΔDV, (ΔDtrunc, ΔVtrunc)
end

function ad_eigh_full_setup(A)
    D, V = eigh_full(A)
    ΔD, ΔV = structured_randn!.(similar.((D, V)))
    ΔV = remove_eigh_gauge_dependence!(ΔV, D, V)
    return (D, V), (ΔD, ΔV)
end

function ad_eigh_vals_setup(A)
    D = eigh_vals(A)
    ΔD = randn!(similar(D))
    return D, ΔD
end

function ad_eigh_trunc_setup(A, truncalg)
    DV, ΔDV = ad_eigh_full_setup(A)
    ind = MatrixAlgebraKit.findtruncated(diagview(DV[1]), truncalg.trunc)
    Dtrunc = Diagonal(diagview(DV[1])[ind])
    Vtrunc = DV[2][:, ind]
    ΔDtrunc = Diagonal(diagview(ΔDV[1])[ind])
    ΔVtrunc = ΔDV[2][:, ind]
    return DV, (Dtrunc, Vtrunc), ΔDV, (ΔDtrunc, ΔVtrunc)
end

function ad_svd_compact_setup(A)
    U, S, Vᴴ = svd_compact(A)
    ΔU, ΔS, ΔVᴴ = structured_randn!.(similar.((U, S, Vᴴ)))
    ΔU, ΔVᴴ = remove_svd_gauge_dependence!(ΔU, ΔVᴴ, U, S, Vᴴ)
    return (U, S, Vᴴ), (ΔU, ΔS, ΔVᴴ)
end

function ad_svd_full_setup(A)
    U, S, Vᴴ = svd_full(A)
    ΔU = structured_randn!(similar(U))
    ΔVᴴ = structured_randn!(similar(Vᴴ))
    ΔU, ΔVᴴ = remove_svd_gauge_dependence!(ΔU, ΔVᴴ, U, S, Vᴴ)
    ΔS = zero(S)
    randn!(diagview(ΔS))
    return (U, S, Vᴴ), (ΔU, ΔS, ΔVᴴ)
end

function ad_svd_vals_setup(A)
    S = svd_vals(A)
    ΔS = randn!(similar(S))
    return S, ΔS
end

function ad_svd_trunc_setup(A, truncalg)
    USVᴴ, ΔUSVᴴ = ad_svd_compact_setup(A)
    ind = MatrixAlgebraKit.findtruncated(diagview(USVᴴ[2]), truncalg.trunc)
    Strunc = Diagonal(diagview(USVᴴ[2])[ind])
    Utrunc = USVᴴ[1][:, ind]
    Vᴴtrunc = USVᴴ[3][ind, :]
    ΔStrunc = Diagonal(diagview(ΔUSVᴴ[2])[ind])
    ΔUtrunc = ΔUSVᴴ[1][:, ind]
    ΔVᴴtrunc = ΔUSVᴴ[3][ind, :]
    return USVᴴ, (Utrunc, Strunc, Vᴴtrunc), ΔUSVᴴ, (ΔUtrunc, ΔStrunc, ΔVᴴtrunc)
end

function ad_left_polar_setup(A)
    WP = left_polar(A)
    ΔWP = structured_randn!.(similar.(WP))
    return WP, ΔWP
end

function ad_right_polar_setup(A)
    PWᴴ = right_polar(A)
    ΔPWᴴ = structured_randn!.(similar.(PWᴴ))
    return PWᴴ, ΔPWᴴ
end

"""
    left_polar_rank_deficient_wrapper(f, L, R, alg)

Wrapper that calls `W, P = f(L * R, alg)` for a rank-deficient product `L * R` and returns
`W * P` and `P`. Parametrizing the input by its factors restricts FD to rank-preserving directions.
"""
left_polar_rank_deficient_wrapper(f, L, R, alg) = left_polar_gauge_invariant_part(f(L * R, alg))

"""
    left_polar!_rank_deficient_wrapper(f!, L, R, alg)

In-place variant of [`left_polar_rank_deficient_wrapper`](@ref).
"""
left_polar!_rank_deficient_wrapper(f!, L, R, alg) =
    left_polar_gauge_invariant_part(call_and_zero!(f!, L * R, alg))

left_polar_gauge_invariant_part((W, P)) = (W * P, P)

"""
    right_polar_rank_deficient_wrapper(f, L, R, alg)

Wrapper that calls `P, Wᴴ = f(L * R, alg)` for a rank-deficient product `L * R` and returns
`P` and `P * Wᴴ`. Parametrizing the input by its factors restricts FD to rank-preserving directions.
"""
right_polar_rank_deficient_wrapper(f, L, R, alg) = right_polar_gauge_invariant_part(f(L * R, alg))

"""
    right_polar!_rank_deficient_wrapper(f!, L, R, alg)

In-place variant of [`right_polar_rank_deficient_wrapper`](@ref).
"""
right_polar!_rank_deficient_wrapper(f!, L, R, alg) =
    right_polar_gauge_invariant_part(call_and_zero!(f!, L * R, alg))

right_polar_gauge_invariant_part((P, Wᴴ)) = (P, P * Wᴴ)

"""
    polar_P_wrapper(f, A, alg)

Wrapper that returns only the positive factor `P` of the polar decomposition `f(A, alg)`.
"""
polar_P_wrapper(f, A, alg) = (F = f(A, alg); f === left_polar ? F[2] : F[1])

function rank_deficient_factors(T, (m, n))
    r = div(min(m, n), 2)
    return instantiate_matrix(T, (m, r)), instantiate_matrix(T, (r, n))
end

"""
    svd_null_projector_wrapper(f, L, R, alg)

Wrapper that calls `U, S, Vᴴ = f(L * R, alg)` for a product `L * R` of rank `r = size(L, 2)`
and returns the orthogonal projectors onto the null spaces, built from the singular vectors
`U₂ = U[:, r+1:end]` and `V₂ᴴ = Vᴴ[r+1:end, :]` of the zero singular values. These singular
vectors are not unique, but the projectors are, provided that the compact SVD fixes the span of
`U₂` (`m ≤ n`) or of `V₂` (`m ≥ n`); only those projectors are returned. Their derivatives
probe the part of the cotangents of `U₂` and `V₂` that is determined by `U₁` and `V₁`.
Parametrizing the input by its factors restricts FD to rank-preserving directions.
"""
svd_null_projector_wrapper(f, L, R, alg) = svd_null_projectors(f(L * R, alg), size(L, 2))

"""
    svd!_null_projector_wrapper(f!, L, R, alg)

In-place variant of [`svd_null_projector_wrapper`](@ref).
"""
svd!_null_projector_wrapper(f!, L, R, alg) =
    svd_null_projectors(call_and_zero!(f!, L * R, alg), size(L, 2))

function svd_null_projectors((U, S, Vᴴ), r)
    m, n = size(U, 1), size(Vᴴ, 2)
    U₂ = U[:, (r + 1):end]
    V₂ᴴ = Vᴴ[(r + 1):end, :]
    m == n && return (U₂ * U₂', V₂ᴴ' * V₂ᴴ)
    return m > n ? V₂ᴴ' * V₂ᴴ : U₂ * U₂'
end

function ad_left_orth_setup(A)
    VC = left_orth(A)
    ΔVC = structured_randn!.(similar.(VC))
    return VC, ΔVC
end
function ad_left_orth_setup(A::Diagonal)
    VC = left_orth(A)
    ΔVC = structured_randn!.(similar.(VC))
    return VC, ΔVC
end

function ad_left_null_setup(A)
    m, n = size(A)
    T = eltype(A)
    N = left_orth(A)[1] * randn!(similar(A, T, min(m, n), m - min(m, n)))
    ΔN = left_orth(A)[1] * randn!(similar(A, T, min(m, n), m - min(m, n)))
    return N, ΔN
end

function ad_right_orth_setup(A)
    m, n = size(A)
    T = eltype(A)
    CVᴴ = right_orth(A)
    ΔCVᴴ = (randn!(similar(A, T, size(CVᴴ[1])...)), randn!(similar(A, T, size(CVᴴ[2])...)))
    return CVᴴ, ΔCVᴴ
end
ad_right_orth_setup(A::Diagonal) = ad_left_orth_setup(A)

function ad_right_null_setup(A)
    m, n = size(A)
    T = eltype(A)
    Nᴴ = randn!(similar(A, T, n - min(m, n), min(m, n))) * right_orth(A)[2]
    ΔNᴴ = randn!(similar(A, T, n - min(m, n), min(m, n))) * right_orth(A)[2]
    return Nᴴ, ΔNᴴ
end
