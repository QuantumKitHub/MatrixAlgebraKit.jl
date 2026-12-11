"""
    iszerotangent(x)

Return true if `x` is of a type that the different AD engines use to communicate
a (co)tangent that is identically zero. By overloading this method, and writing
pullback definitions in term of it, we will be able to hook into different AD
ecosystems
"""
function iszerotangent end

iszerotangent(::Any) = false
iszerotangent(::Nothing) = true

# Solve the Sylvester equation `P * X + X * P = C` for a Hermitian positive semidefinite `P`
# with eigendecomposition `P = U * Diagonal(d) * U'`.
function _sylvester_psd(U, d, C, tol)
    CU = C * U
    Y = U' * CU
    dd = d .+ transpose(d)
    Δ = maximum(abs, (abs.(dd ./ 2) .< tol) .* Y; init = zero(real(eltype(Y))))
    Y .*= inv_safe.(dd, tol)
    UY = mul!(CU, U, Y)
    UYUd = mul!(Y, UY, U')
    return UYUd, Δ
end

# Remove from `X` its block within the null space of the Hermitian positive semidefinite
# `P = U * Diagonal(d) * U'`, i.e. the eigenvectors with eigenvalues smaller than `tol`.
function _remove_null_block!(X, U, d, tol)
    isnull = abs.(d) .< tol
    any(isnull) || return X
    XU = X * U
    Y = U' * XU
    Y .*= isnull .& transpose(isnull)
    return mul!(X, U, mul!(XU, Y, U'), -1, 1)
end

"""
    select_indices(r::AbstractRange, ind)

Compute `r[ind]` without iterating over `ind`, so that this also works for an `ind` that
lives on a device.
"""
select_indices(r::AbstractRange, ind) = r[ind]
select_indices(r::AbstractRange, ind::AbstractRange{<:Integer}) = r[ind]
function select_indices(r::AbstractRange, ind::AbstractVector{<:Integer})
    checkbounds(r, ind)
    return first(r) .+ step(r) .* (ind .- 1)
end
# `Bool <: Integer`, so logical masks need to
# be converted *before* the arithmetic above
function select_indices(r::AbstractRange, ind::AbstractVector{Bool})
    checkbounds(r, ind)
    return select_indices(r, findall(ind))
end

"""
    is_leading_index(ind, p::Int)

Check whether `ind` selects the first `p` values in order, i.e. whether `ind == 1:p`, without
iterating over `ind`, so that this also works for an `ind` that lives on a device.
"""
is_leading_index(ind::AbstractRange, p::Int) = ind == 1:p
is_leading_index(ind::AbstractVector, p::Int) = length(ind) == p && all(ind .== 1:p)

"""
    accelerative_smith_iteration!(X, Xₙ, G, w, atol, maxiter)

Solve `X = B + G * X * Diagonal(w)` by summing the Neumann series
`X = Σₖ Gᵏ * B * Diagonal(w)ᵏ` by doubling (Smith's method), i.e. by repeatedly adding
`G^(2ʲ) * X * Diagonal(w)^(2ʲ)` to `X` until the norm of that increment drops below `atol`,
for at most `maxiter` steps.

On entry, `X` contains `B`, and it is overwritten with the result. `Xₙ` is used as a buffer,
and `G` and `w` are overwritten. `w` is normalized such that `maximum(abs, w) == 1`, so that
squaring it can only shrink it; `G` is scaled by the inverse factor to compensate.

Reference: https://doi.org/10.1016/j.aml.2009.01.012.
"""
function accelerative_smith_iteration!(X, Xₙ, G, w, atol, maxiter)
    Gₙ = similar(G)
    wmax = maximum(abs, w)
    w ./= wmax
    G .*= wmax
    for k in 1:maxiter
        Xₙ = rmul!(mul!(Xₙ, G, X), Diagonal(w))
        if maximum(abs, Xₙ) < atol
            break
        end
        X .+= Xₙ
        if k == maxiter
            @warn "Sylvester iteration did not converge after $k iterations, final norm of X: $(maximum(abs, X))"
            break
        end
        w .= w .^ 2
        Gₙ = mul!(Gₙ, G, G)
        G, Gₙ = Gₙ, G
    end
    return X
end

"""
    antihermitian_columns!(X, ind)

Given the columns `X = M[:, ind]` of a square matrix `M` that is nonzero only in its columns
`ind`, overwrite `X` with the same columns of the antihermitian part `(M - M') / 2` and return it.
Here `M'` is nonzero only in the rows `ind`, so it only contributes to the square block
`X[ind, :] = M[ind, ind]` on the diagonal of `M`.
"""
function antihermitian_columns!(X, ind)
    # NOTE: all columns in order (e.g. from `ind = Colon()` in the pullback): the original in-place projection
    is_leading_index(ind, size(X, 1)) && return project_antihermitian!(X)
    Xdiag = project_antihermitian!(X[ind, :]) # the diagonal block M[ind, ind]
    X ./= 2
    X[ind, :] .= Xdiag
    return X
end
