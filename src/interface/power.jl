"""
    power(D::Diagonal, p::Real; atol=nothing, rtol=nothing) -> R
    power(D::Diagonal, p::Real, alg::AbstractAlgorithm) -> R
    power!(D::Diagonal, p::Real, [R::Diagonal]; atol=nothing, rtol=nothing) -> R
    power!(D::Diagonal, p::Real, [R::Diagonal], alg::AbstractAlgorithm) -> R

Compute the principal matrix power ``D^p``.
Use complex input for fractional powers of negative entries.
`power!` overwrites and returns `R`, or `D` if no destination is supplied.

For negative powers, exact zeros are singular unless a tolerance is supplied.
With either tolerance set, discard zeros and entries with magnitude strictly below ``\\max(\\mathrm{atol}, \\mathrm{rtol} \\max_i |D_{ii}|)``, treating an omitted tolerance as zero.
Nonnegative powers ignore both tolerances.

See also [`power_pullback!`](@ref).
"""
@functiondef n_args = 2 power

"""Select the default power algorithm from the matrix type."""
default_power_algorithm(A::AbstractMatrix; kwargs...) = default_power_algorithm(typeof(A); kwargs...)
default_power_algorithm(::Type{<:Diagonal}; kwargs...) = DiagonalAlgorithm(; kwargs...)

function default_algorithm(::typeof(power!), ::Type{Tuple{A, P}}; kwargs...) where {A, P <: Real}
    return default_power_algorithm(A; kwargs...)
end
