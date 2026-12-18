"""
    power_pushforward!(H, D::Diagonal, R::Diagonal, dR, p::Real) -> dR

Write the matrix derivative of [`power`](@ref) at `D` in the direction `H` to `dR`, holding `p` fixed.
A full matrix direction requires a full output buffer.
Use the original input and result as in [`power_pullback!`](@ref).
"""
function power_pushforward!(H::AbstractMatrix, D::Diagonal, R::Diagonal, dR::AbstractMatrix, p::Real)
    dR isa Diagonal && !(H isa Diagonal) &&
        throw(ArgumentError("full power direction requires a full destination"))
    _with_power_slopes(dR, H, D, R, p) do dst, src, L
        H isa Diagonal && !(dR isa Diagonal) && fill!(dR, zero(eltype(dR)))
        dst .= L .* src
    end
    return dR
end
