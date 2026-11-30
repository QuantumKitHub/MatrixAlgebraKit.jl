module MatrixAlgebraKitEnzymeExt

using MatrixAlgebraKit
using MatrixAlgebraKit: copy_input, initialize_output, zero!, has_equal_storage
using MatrixAlgebraKit: diagview, inv_safe, truncate, TruncationStrategy
using MatrixAlgebraKit: qr_pullback!, lq_pullback!
using MatrixAlgebraKit: qr_pushforward!, lq_pushforward!
using MatrixAlgebraKit: qr_null_pullback!, lq_null_pullback!
using MatrixAlgebraKit: qr_null_pushforward!, lq_null_pushforward!
using MatrixAlgebraKit: eig_pullback!, eigh_pullback!, eig_vals_pullback!, eigh_vals_pullback!
using MatrixAlgebraKit: eig_pushforward!, eigh_pushforward!, eig_vals_pushforward!, eigh_vals_pushforward!
using MatrixAlgebraKit: svd_pullback!, svd_vals_pullback!
using MatrixAlgebraKit: svd_pushforward!, svd_vals_pushforward!
using MatrixAlgebraKit: left_polar_pullback!, right_polar_pullback!
using MatrixAlgebraKit: left_polar_pushforward!, right_polar_pushforward!
using Enzyme
using Enzyme.EnzymeCore
using Enzyme.EnzymeCore: EnzymeRules
using LinearAlgebra

@inline EnzymeRules.inactive_type(::Type{Alg}) where {Alg <: MatrixAlgebraKit.AbstractAlgorithm} = true
@inline EnzymeRules.inactive_type(::Type{TS}) where {TS <: TruncationStrategy} = true
@inline EnzymeRules.inactive(::typeof(MatrixAlgebraKit.select_algorithm), func::F, A::AbstractMatrix, alg::Alg) where {F, Alg} = true
@inline EnzymeRules.inactive(::typeof(MatrixAlgebraKit.default_algorithm), func::F, A::AbstractMatrix) where {F} = true
@inline EnzymeRules.inactive(::typeof(MatrixAlgebraKit.check_input), func::F, A::AbstractMatrix, alg::Alg) where {F, Alg} = true
@inline EnzymeRules.inactive(::typeof(MatrixAlgebraKit.check_input), func::F, A::AbstractMatrix, arg::Any, alg::Alg) where {F, Alg} = true
@inline EnzymeRules.inactive(::typeof(MatrixAlgebraKit.check_hermitian), A::AbstractMatrix, alg::Alg) where {Alg} = true
@inline EnzymeRules.inactive(::typeof(MatrixAlgebraKit.defaulttol), ::Any) = true
@inline EnzymeRules.inactive(::typeof(MatrixAlgebraKit.default_pullback_gauge_atol), ::Any) = true
@inline EnzymeRules.inactive(::typeof(MatrixAlgebraKit.default_pullback_gauge_atol), ::Any, ::Any...) = true
@inline EnzymeRules.inactive(::typeof(MatrixAlgebraKit.default_pullback_degeneracy_atol), ::Any) = true
@inline EnzymeRules.inactive(::typeof(MatrixAlgebraKit.default_pullback_rank_atol), ::Any) = true
@inline EnzymeRules.inactive(::typeof(MatrixAlgebraKit.default_pullback_complement_atol), ::Any...) = true
@inline EnzymeRules.inactive(::typeof(MatrixAlgebraKit.default_hermitian_tol), ::AbstractMatrix) = true

#----------- NOTE about derivatives ---------
# Each Enzyme augmented_return + reverse pair
# has a "tape" or "cache" -- we can place
# variables on this tape that can be accessed
# in the return pass *after* they have been
# "filled in" with accumulated derivatives.
# For many of the rules here, we may create a
# placeholder (usually called `dret`) for
# variables which may be instantiated, then,
# earlier in the reverse pass, this `dret` is
# filled in with accumulated derivatives for
# the created variable. It can then be used
# to update the derivative of `A` or any
# other provided input variable.
#--------------------------------------------

# two-argument factorizations like LQ, QR, EIG
for (f, pb) in (
        (qr_full!, qr_pullback!),
        (lq_full!, lq_pullback!),
        (qr_compact!, qr_pullback!),
        (lq_compact!, lq_pullback!),
        (eig_full!, eig_pullback!),
        (eigh_full!, eigh_pullback!),
    )
    @eval begin
        function EnzymeRules.augmented_primal(
                config::EnzymeRules.RevConfigWidth{1},
                func::Const{typeof($f)},
                ::Type{RT},
                A::Annotation,
                arg::Annotation{Tuple{TA, TB}},
                alg::Const{<:MatrixAlgebraKit.AbstractAlgorithm},
            ) where {RT, TA, TB}
            # A is overwritten in the primal, but not used in the pullback, so we do not need to cache it.
            ret = func.val(A.val, arg.val, alg.val)
            # if arg.val === ret, the annotation must be Duplicated or DuplicatedNoNeed
            # if arg isa Const, ret may still be modified further down the call graph so we should
            # copy it to protect ourselves
            A_is_arg1 = !isa(A, Const) && has_equal_storage(A.val, arg.val[1])
            A_is_arg2 = !isa(A, Const) && has_equal_storage(A.val, arg.val[2])
            A_is_arg = A_is_arg1 || A_is_arg2
            cache_arg = arg.val !== ret || A_is_arg || EnzymeRules.overwritten(config)[3] ? copy.(ret) : ret
            dret = if EnzymeRules.needs_shadow(config) && ((TA == Nothing && TB == Nothing) || isa(arg, Const))
                make_zero.(ret)
            elseif EnzymeRules.needs_shadow(config)
                arg.dval
            else
                nothing
            end
            primal = EnzymeRules.needs_primal(config) ? ret : nothing
            return EnzymeRules.AugmentedReturn(primal, dret, (cache_arg, dret))
        end
        function EnzymeRules.reverse(
                config::EnzymeRules.RevConfigWidth{1},
                func::Const{typeof($f)},
                ::Type{RT},
                cache,
                A::Annotation,
                arg::Annotation{Tuple{TA, TB}},
                alg::Const{<:MatrixAlgebraKit.AbstractAlgorithm},
            ) where {RT, TA, TB}
            cache_arg, darg = cache
            # A is not used in the pullback; since we have destroyed A, we insert Aval = nothing
            # to trigger an error in case the pushfward is modified to directly use A
            Aval = nothing
            A_is_arg1 = !isa(A, Const) && has_equal_storage(A.dval, arg.dval[1])
            A_is_arg2 = !isa(A, Const) && has_equal_storage(A.dval, arg.dval[2])
            A_is_arg = A_is_arg1 || A_is_arg2
            argval = cache_arg
            if !isa(A, Const)
                ΔA = A_is_arg ? make_zero(A.dval) : A.dval
                $pb(ΔA, Aval, argval, darg)
                A_is_arg && (A.dval .= ΔA)
            end
            if !isa(arg, Const)
                A_is_arg1 || make_zero!(arg.dval[1])
                A_is_arg2 || make_zero!(arg.dval[2])
            end
            return (nothing, nothing, nothing)
        end
    end
end

# For real matrices, Enzyme differentiates SVD-based polar through the SVD rules. For complex
# matrices it can't yet.
const PolarAlgs = Union{MatrixAlgebraKit.DiagonalAlgorithm, MatrixAlgebraKit.PolarNewton}
for (f, pb, pf) in (
            (:left_polar!, :left_polar_pullback!, :left_polar_pushforward!),
            (:right_polar!, :right_polar_pullback!, :right_polar_pushforward!),
        ), (AT, AlgT) in (
            (:Annotation, :PolarAlgs),
            (:(Annotation{<:AbstractMatrix{<:Complex}}), :(MatrixAlgebraKit.PolarViaSVD)),
        )
    @eval begin
        function EnzymeRules.augmented_primal(
                config::EnzymeRules.RevConfigWidth{1},
                func::Const{typeof($f)},
                ::Type{RT},
                A::$AT,
                arg::Annotation{Tuple{TA, TB}},
                alg::Const{<:$AlgT},
            ) where {RT, TA, TB}
            # A is overwritten in the primal, but not used in the pullback, so we do not need to cache it.
            ret = func.val(A.val, arg.val, alg.val)
            # if arg.val === ret, the annotation must be Duplicated or DuplicatedNoNeed
            # if arg isa Const, ret may still be modified further down the call graph so we should
            # copy it to protect ourselves
            A_is_arg1 = !isa(A, Const) && has_equal_storage(A.val, arg.val[1])
            A_is_arg2 = !isa(A, Const) && has_equal_storage(A.val, arg.val[2])
            A_is_arg = A_is_arg1 || A_is_arg2
            cache_arg = arg.val !== ret || A_is_arg || EnzymeRules.overwritten(config)[3] ? copy.(ret) : ret
            dret = if EnzymeRules.needs_shadow(config) && ((TA == Nothing && TB == Nothing) || isa(arg, Const))
                make_zero.(ret)
            elseif EnzymeRules.needs_shadow(config)
                arg.dval
            else
                nothing
            end
            primal = EnzymeRules.needs_primal(config) ? ret : nothing
            return EnzymeRules.AugmentedReturn(primal, dret, (cache_arg, dret))
        end
        function EnzymeRules.reverse(
                config::EnzymeRules.RevConfigWidth{1},
                func::Const{typeof($f)},
                ::Type{RT},
                cache,
                A::$AT,
                arg::Annotation{Tuple{TA, TB}},
                alg::Const{<:$AlgT},
            ) where {RT, TA, TB}
            cache_arg, darg = cache
            # A is not used in the pullback; since we have destroyed A, we insert Aval = nothing
            # to trigger an error in case the pushfward is modified to directly use A
            Aval = nothing
            A_is_arg1 = !isa(A, Const) && has_equal_storage(A.dval, arg.dval[1])
            A_is_arg2 = !isa(A, Const) && has_equal_storage(A.dval, arg.dval[2])
            A_is_arg = A_is_arg1 || A_is_arg2
            argval = cache_arg
            if !isa(A, Const)
                ΔA = A_is_arg ? make_zero(A.dval) : A.dval
                $pb(ΔA, Aval, argval, darg)
                A_is_arg && (A.dval .= ΔA)
            end
            if !isa(arg, Const)
                A_is_arg1 || make_zero!(arg.dval[1])
                A_is_arg2 || make_zero!(arg.dval[2])
            end
            return (nothing, nothing, nothing)
        end
        function EnzymeRules.forward(
                config::EnzymeRules.FwdConfigWidth{1},
                func::Const{typeof($f)},
                ::Type{RT},
                A::$AT,
                arg::Annotation,
                alg::Annotation{<:$AlgT},
            ) where {RT}
            A_is_arg1 = !isa(A, Const) && has_equal_storage(A.val, arg.val[1])
            A_is_arg2 = !isa(A, Const) && has_equal_storage(A.val, arg.val[2])
            A_is_arg = A_is_arg1 || A_is_arg2
            $f(A.val, arg.val, alg.val)
            if !isa(A, Const) && !isa(arg, Const)
                $pf(A.dval, A.val, arg.val, arg.dval)
            end
            !A_is_arg && make_zero!(A.dval)
            if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
                return arg
            elseif EnzymeRules.needs_primal(config)
                return arg.val
            elseif EnzymeRules.needs_shadow(config)
                return arg.dval
            else
                return nothing
            end
        end
    end
end


for (f, pf) in (
        (:eigh_full!, :eigh_pushforward!),
        (:eig_full!, :eig_pushforward!),
        (:qr_full!, :qr_pushforward!),
        (:lq_full!, :lq_pushforward!),
        (:qr_compact!, :qr_pushforward!),
        (:lq_compact!, :lq_pushforward!),
    )
    @eval begin
        function EnzymeRules.forward(
                config::EnzymeRules.FwdConfigWidth{1},
                func::Const{typeof($f)},
                ::Type{RT},
                A::Annotation,
                arg::Annotation,
                alg::Annotation{<:MatrixAlgebraKit.AbstractAlgorithm},
            ) where {RT}
            A_is_arg1 = !isa(A, Const) && has_equal_storage(A.val, arg.val[1])
            A_is_arg2 = !isa(A, Const) && has_equal_storage(A.val, arg.val[2])
            A_is_arg = A_is_arg1 || A_is_arg2
            $f(A.val, arg.val, alg.val)
            if !isa(A, Const) && !isa(arg, Const)
                $pf(A.dval, A.val, arg.val, arg.dval)
            end
            !A_is_arg && make_zero!(A.dval)
            if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
                return arg
            elseif EnzymeRules.needs_primal(config)
                return arg.val
            elseif EnzymeRules.needs_shadow(config)
                return arg.dval
            else
                return nothing
            end
        end
    end
end

for (f, pb, pf) in (
        (qr_null!, qr_null_pullback!, qr_null_pushforward!),
        (lq_null!, lq_null_pullback!, lq_null_pushforward!),
    )
    @eval begin
        function EnzymeRules.augmented_primal(
                config::EnzymeRules.RevConfigWidth{1},
                func::Const{typeof($f)},
                ::Type{RT},
                A::Annotation,
                arg::Annotation{TA},
                alg::Const{<:MatrixAlgebraKit.AbstractAlgorithm},
            ) where {RT, TA}
            # here, A IS directly used in the pullback, and overwritten
            # in the forward primal call, so we MUST cache its value
            cache_A = copy(A.val)
            ret = func.val(A.val, arg.val, alg.val)
            # if arg.val == ret, the annotation must be Duplicated or DuplicatedNoNeed
            # if arg isa Const, ret may still be modified further down the call graph so we should
            # copy it to protect ourselves
            cache_arg = (arg.val !== ret) || EnzymeRules.overwritten(config)[3] ? copy(ret) : nothing
            # on 1.10, Enzyme can get confused about whether it needs the shadow
            if EnzymeRules.needs_shadow(config)
                dret = (TA == Nothing || isa(arg, Const)) ? zero(ret) : arg.dval
            else
                dret = nothing
            end
            primal = EnzymeRules.needs_primal(config) ? ret : nothing
            return EnzymeRules.AugmentedReturn(primal, dret, (cache_A, cache_arg, dret))
        end
        function EnzymeRules.reverse(
                config::EnzymeRules.RevConfigWidth{1},
                func::Const{typeof($f)},
                ::Type{RT},
                cache,
                A::Annotation,
                arg::Annotation,
                alg::Const{<:MatrixAlgebraKit.AbstractAlgorithm},
            ) where {RT}
            cache_A, cache_arg, darg = cache
            Aval = cache_A
            argval = something(cache_arg, arg.val)
            # on 1.10, Enzyme can get confused about whether it needs the shadow
            # replace the dret with the arg.dval in the case it's nothing
            argdval = something(darg, arg.dval)
            if !isa(A, Const)
                $pb(A.dval, Aval, argval, argdval)
            end
            !isa(arg, Const) && make_zero!(arg.dval)
            return (nothing, nothing, nothing)
        end
        function EnzymeRules.forward(
                config::EnzymeRules.FwdConfigWidth{1},
                func::Const{typeof($f)},
                ::Type{RT},
                A::Annotation,
                arg::Annotation,
                alg::Annotation{<:MatrixAlgebraKit.AbstractAlgorithm},
            ) where {RT}
            # here, A IS directly used in the pushforward, and overwritten
            # in the primal call, so we MUST copy its value
            Ac = copy(A.val)
            $f(A.val, arg.val, alg.val)
            if !isa(A, Const) && !isa(arg, Const)
                $pf(A.dval, Ac, arg.val, arg.dval)
            end
            !isa(A, Const) && make_zero!(A.dval)
            if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
                return arg
            elseif EnzymeRules.needs_primal(config)
                return arg.val
            elseif EnzymeRules.needs_shadow(config)
                return arg.dval
            else
                return nothing
            end
        end
    end
end

for f! in (:svd_compact!, :svd_full!)
    @eval begin
        function EnzymeRules.augmented_primal(
                config::EnzymeRules.RevConfigWidth{1},
                func::Const{typeof($f!)},
                ::Type{RT},
                A::Annotation,
                USVᴴ::Annotation{Tuple{TU, TS, TVᴴ}},
                alg::Const{<:MatrixAlgebraKit.AbstractAlgorithm},
            ) where {RT, TU, TS, TVᴴ}
            # A is overwritten in the primal, but not used in the pullback, so we do not need to cache it.
            ret = func.val(A.val, USVᴴ.val, alg.val)
            cache_USVᴴ = copy.(ret)
            # the USVᴴ may be nothing for eltypes handled by GenericLinearAlgebra
            dret = if EnzymeRules.needs_shadow(config)
                ((TU == TS == TVᴴ == Nothing) || isa(USVᴴ, Const)) ? make_zero(ret) : USVᴴ.dval
            else
                nothing
            end
            primal = EnzymeRules.needs_primal(config) ? ret : nothing
            return EnzymeRules.AugmentedReturn(primal, dret, (cache_USVᴴ, dret))
        end
        function EnzymeRules.reverse(
                config::EnzymeRules.RevConfigWidth{1},
                func::Const{typeof($f!)},
                ::Type{RT},
                cache,
                A::Annotation,
                USVᴴ::Annotation,
                alg::Const{<:MatrixAlgebraKit.AbstractAlgorithm},
            ) where {RT}
            cache_USVᴴ, dUSVᴴ = cache
            # A is not used in the pullback; since we have destroyed A, we insert Aval = nothing
            # to trigger an error in case the pushfward is modified to directly use A
            Aval = nothing
            USVᴴval = cache_USVᴴ
            if !isa(A, Const)
                svd_pullback!(A.dval, Aval, USVᴴval, dUSVᴴ)
            end
            !isa(USVᴴ, Const) && make_zero!(USVᴴ.dval)
            return (nothing, nothing, nothing)
        end
        function EnzymeRules.forward(
                config::EnzymeRules.FwdConfigWidth{1},
                func::Const{typeof($f!)},
                ::Type{RT},
                A::Annotation{TA},
                USVᴴ::Annotation,
                alg::Const{<:MatrixAlgebraKit.AbstractAlgorithm},
            ) where {RT, TA}
            $f!(A.val, USVᴴ.val, alg.val)
            A_is_arg = !isa(A, Const) && has_equal_storage(A.dval, USVᴴ.dval[2])
            if !isa(A, Const)
                !isa(USVᴴ, Const) && svd_pushforward!(A.dval, A.val, USVᴴ.val, USVᴴ.dval)
                !A_is_arg && make_zero!(A.dval)
            end
            if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
                return USVᴴ
            elseif EnzymeRules.needs_primal(config)
                return USVᴴ.val
            elseif EnzymeRules.needs_shadow(config)
                return USVᴴ.dval
            else
                return nothing
            end
        end
    end
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        func::Const{typeof(svd_trunc_no_error!)},
        ::Type{RT},
        A::Annotation,
        USVᴴ::Annotation{Tuple{TU, TS, TVᴴ}},
        alg::Const{<:MatrixAlgebraKit.AbstractAlgorithm},
    ) where {RT, TU, TS, TVᴴ}
    # A is overwritten in the primal, but not used in the pullback, so we do not need to cache it.
    ret = svd_compact!(A.val, USVᴴ.val, alg.val.alg)
    cache_USVᴴ = (USVᴴ.val !== ret) || EnzymeRules.overwritten(config)[3] ? copy.(ret) : nothing
    USVᴴ′, ind = MatrixAlgebraKit.truncate(svd_trunc!, ret, alg.val.trunc)
    primal = EnzymeRules.needs_primal(config) ? USVᴴ′ : nothing
    dret = if EnzymeRules.needs_shadow(config)
        make_zero(USVᴴ′)
    else
        nothing
    end
    return EnzymeRules.AugmentedReturn(primal, dret, (cache_USVᴴ, dret, ind))
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        func::Const{typeof(svd_trunc_no_error!)},
        ::Type{RT},
        cache,
        A::Annotation,
        USVᴴ::Annotation,
        alg::Const{<:MatrixAlgebraKit.AbstractAlgorithm},
    ) where {RT}
    cache_USVᴴ, dUSVᴴ, ind = cache
    # A is not used in the pullback; since we have destroyed A, we insert Aval = nothing
    # to trigger an error in case the pullback is modified to directly use A
    Aval = nothing
    USVᴴval = something(cache_USVᴴ, USVᴴ.val)
    if !isa(A, Const)
        svd_pullback!(A.dval, Aval, USVᴴval, dUSVᴴ, ind)
    end
    !isa(USVᴴ, Const) && make_zero!(USVᴴ.dval)
    return (nothing, nothing, nothing)
end

for (f, trunc_f, full_f, pb) in (
        (:eigh_trunc_no_error!, :eigh_trunc!, :eigh_full!, :eigh_pullback!),
        (:eig_trunc_no_error!, :eig_trunc!, :eig_full!, :eig_pullback!),
    )
    @eval function EnzymeRules.augmented_primal(
            config::EnzymeRules.RevConfigWidth{1},
            func::Const{typeof($f)},
            ::Type{RT},
            A::Annotation,
            DV::Annotation{Tuple{TA, TB}},
            alg::Const{<:MatrixAlgebraKit.AbstractAlgorithm},
        ) where {RT, TA, TB}
        # A is overwritten in the primal, but not used in the pullback, so we do not need to cache it.
        ret = $full_f(A.val, DV.val, alg.val.alg)
        # but the output may share storage with A (e.g. D for complex Diagonal input), so then we cache it
        A_is_DV = !isa(A, Const) && (has_equal_storage(A.val, DV.val[1]) || has_equal_storage(A.val, DV.val[2]))
        cache_DV = (DV.val !== ret) || A_is_DV || EnzymeRules.overwritten(config)[3] ? copy.(ret) : nothing
        DV′, ind = truncate($trunc_f, ret, alg.val.trunc)
        primal = EnzymeRules.needs_primal(config) ? DV′ : nothing
        dret = if EnzymeRules.needs_shadow(config)
            make_zero(DV′)
        else
            nothing
        end
        return EnzymeRules.AugmentedReturn(primal, dret, (cache_DV, dret, ind))
    end
    @eval function EnzymeRules.reverse(
            config::EnzymeRules.RevConfigWidth{1},
            func::Const{typeof($f)},
            ::Type{RT},
            cache,
            A::Annotation,
            DV::Annotation,
            alg::Const{<:MatrixAlgebraKit.AbstractAlgorithm},
        ) where {RT}
        cache_DV, dDVtrunc, ind = cache
        # A is not used in the pullback; since we have destroyed A, we insert Aval = nothing
        # to trigger an error in case the pullback is modified to directly use A
        Aval = nothing
        DVval = something(cache_DV, DV.val)
        if !isa(A, Const)
            $pb(A.dval, Aval, DVval, dDVtrunc, ind)
        end
        if !isa(DV, Const)
            if A.dval !== DV.dval[1]
                make_zero!(DV.dval)
            else
                make_zero!(DV.dval[2])
            end
        end
        return (nothing, nothing, nothing)
    end
end

for (f!, f_full!, pb!, pf!) in (
        (:eig_vals!, :eig_full!, :eig_vals_pullback!, :eig_vals_pushforward!),
        (:eigh_vals!, :eigh_full!, :eigh_vals_pullback!, :eigh_vals_pushforward!),
    )
    @eval begin
        function EnzymeRules.augmented_primal(
                config::EnzymeRules.RevConfigWidth{1},
                func::Const{typeof($f!)},
                ::Type{RT},
                A::Annotation,
                D::Annotation{TD},
                alg::Annotation{<:MatrixAlgebraKit.AbstractAlgorithm},
            ) where {RT, TD}
            # A is overwritten in the primal, but not used in the pullback, so we do not need to cache it.
            nD, V = $f_full!(A.val, alg.val)
            ret = TD == Nothing ? diagview(nD) : copy!(D.val, diagview(nD))
            cache_D = (D.val !== ret) || EnzymeRules.overwritten(config)[3] ? copy(ret) : nothing
            primal = EnzymeRules.needs_primal(config) ? ret : nothing
            # on 1.10, Enzyme can get confused about whether it needs the shadow
            # create dret no matter what to account for this
            dret = TD == Nothing || isa(D, Const) ? zero(ret) : D.dval
            shadow = EnzymeRules.needs_shadow(config) ? dret : nothing
            return EnzymeRules.AugmentedReturn(primal, shadow, (cache_D, dret, V))
        end
        function EnzymeRules.reverse(
                config::EnzymeRules.RevConfigWidth{1},
                func::Const{typeof($f!)},
                ::Type{RT},
                cache,
                A::Annotation{TA},
                D::Annotation,
                alg::Const{<:MatrixAlgebraKit.AbstractAlgorithm},
            ) where {RT, TA}
            cache_D, dD, V = cache
            Dval = something(cache_D, D.val)
            # A is not used in the pullback; since we have destroyed A, we insert Aval = nothing
            # to trigger an error in case the pullback is modified to directly use A
            Aval = nothing
            A_is_arg = !isa(A, Const) && has_equal_storage(A.dval, D.dval)
            if !isa(A, Const)
                ΔA = A_is_arg ? make_zero(A.dval) : A.dval
                $pb!(ΔA, Aval, (diagonal(Dval), V), dD)
                A_is_arg && (A.dval .= ΔA)
            end
            !isa(D, Const) && !A_is_arg && make_zero!(D.dval)
            return (nothing, nothing, nothing)
        end
        function EnzymeRules.forward(
                config::EnzymeRules.FwdConfigWidth{1},
                func::Const{typeof($f!)},
                ::Type{RT},
                A::Annotation{TA},
                D::Annotation,
                alg::Const{<:MatrixAlgebraKit.AbstractAlgorithm},
            ) where {RT, TA}
            A_is_arg = !isa(A, Const) && has_equal_storage(A.dval, D.dval)
            DV = $f_full!(A.val, alg.val)
            Dval, V = DV
            if !isa(A, Const) && !isa(D, Const)
                ΔD = A_is_arg ? make_zero(D.dval) : D.dval
                $pf!(A.dval, A.val, DV, ΔD)
                A_is_arg && (D.dval .= ΔD)
            end
            copyto!(D.val, diagview(Dval))
            !isa(A, Const) && !A_is_arg && make_zero!(A.dval)
            if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
                return D
            elseif EnzymeRules.needs_primal(config)
                return D.val
            elseif EnzymeRules.needs_shadow(config)
                return D.dval
            else
                return nothing
            end
        end
    end
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        func::Const{typeof(svd_vals!)},
        ::Type{RT},
        A::Annotation,
        S::Annotation{TS},
        alg::Annotation{<:MatrixAlgebraKit.AbstractAlgorithm},
    ) where {RT, TS}
    # A is overwritten in the primal, but not used in the pullback, so we do not need to cache it.
    U, nS, Vᴴ = svd_compact!(A.val, alg.val)
    ret = TS == Nothing ? diagview(nS) : copy!(S.val, diagview(nS))
    cache_S = (S.val !== ret) || EnzymeRules.overwritten(config)[3] ? copy(ret) : nothing
    primal = EnzymeRules.needs_primal(config) ? ret : nothing
    # on 1.10, Enzyme can get confused about whether it needs the shadow
    # create dret no matter what to account for this
    dret = TS == Nothing || isa(S, Const) ? make_zero(ret) : S.dval
    shadow = EnzymeRules.needs_shadow(config) ? dret : nothing
    return EnzymeRules.AugmentedReturn(primal, shadow, (cache_S, dret, U, Vᴴ))
end
function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        func::Const{typeof(svd_vals!)},
        ::Type{RT},
        cache,
        A::Annotation{TA},
        S::Annotation,
        alg::Const{<:MatrixAlgebraKit.AbstractAlgorithm},
    ) where {RT, TA}
    cache_S, dS, U, Vᴴ = cache
    # A is not used in the pullback; since we have destroyed A, we insert Aval = nothing
    # to trigger an error in case the pushfward is modified to directly use A
    Aval = nothing
    Sval = something(cache_S, S.val)
    A_is_arg = !isa(A, Const) && has_equal_storage(A.dval, S.dval)
    if !isa(A, Const)
        ΔA = A_is_arg ? make_zero(A.dval) : A.dval
        svd_vals_pullback!(ΔA, Aval, (U, diagonal(Sval), Vᴴ), dS)
        A_is_arg && (A.dval .= ΔA)
    end
    !isa(S, Const) && !A_is_arg && make_zero!(S.dval)
    return (nothing, nothing, nothing)
end
function EnzymeRules.forward(
        config::EnzymeRules.FwdConfigWidth{1},
        func::Const{typeof(svd_vals!)},
        ::Type{RT},
        A::Annotation{TA},
        S::Annotation,
        alg::Const{<:MatrixAlgebraKit.AbstractAlgorithm},
    ) where {RT, TA}
    A_is_arg = !isa(A, Const) && has_equal_storage(A.dval, S.dval)
    USVᴴ = svd_compact!(A.val, alg.val)
    if !isa(A, Const) && !isa(S, Const)
        ΔS = A_is_arg ? make_zero(S.dval) : S.dval
        svd_vals_pushforward!(A.dval, A.val, USVᴴ, ΔS)
        A_is_arg && (S.dval .= ΔS)
    end
    !A_is_arg && make_zero!(A.dval)
    copyto!(S.val, diagview(USVᴴ[2]))
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return S
    elseif EnzymeRules.needs_primal(config)
        return S.val
    elseif EnzymeRules.needs_shadow(config)
        return S.dval
    else
        return nothing
    end
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfigWidth{1},
        func::Const{typeof(truncate)},
        ::Type{RT},
        f::Const{<:Union{typeof(eigh_trunc!), typeof(eig_trunc!)}},
        DV::Annotation,
        strategy::Annotation{<:TruncationStrategy},
    ) where {RT}
    (Dtrunc, Vtrunc), ind = MatrixAlgebraKit.truncate(f.val, DV.val, strategy.val)
    dDtrunc = isa(DV, Const) ? nothing : Diagonal(diagview(DV.dval[1])[ind])
    dVtrunc = isa(DV, Const) ? nothing : DV.dval[2][:, ind]
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return Duplicated(((Dtrunc, Vtrunc), ind), ((dDtrunc, dVtrunc), make_zero(ind)))
    elseif EnzymeRules.needs_primal(config)
        return ((Dtrunc, Vtrunc), ind)
    elseif EnzymeRules.needs_shadow(config)
        return ((dDtrunc, dVtrunc), make_zero(ind))
    else
        return nothing
    end
end

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfigWidth{1},
        func::Const{typeof(truncate)},
        ::Type{RT},
        f::Const{typeof(svd_trunc!)},
        USVᴴ::Annotation,
        strategy::Annotation{<:TruncationStrategy},
    ) where {RT}
    (Utrunc, Strunc, Vᴴtrunc), ind = MatrixAlgebraKit.truncate(f.val, USVᴴ.val, strategy.val)
    dUtrunc = isa(USVᴴ, Const) ? nothing : USVᴴ.dval[1][:, ind]
    dStrunc = isa(USVᴴ, Const) ? nothing : Diagonal(diagview(USVᴴ.dval[2])[ind])
    dVᴴtrunc = isa(USVᴴ, Const) ? nothing : USVᴴ.dval[3][ind, :]
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return Duplicated(((Utrunc, Strunc, Vᴴtrunc), ind), ((dUtrunc, dStrunc, dVᴴtrunc), make_zero(ind)))
    elseif EnzymeRules.needs_primal(config)
        return ((Utrunc, Strunc, Vᴴtrunc), ind)
    elseif EnzymeRules.needs_shadow(config)
        return ((dUtrunc, dStrunc, dVᴴtrunc), make_zero(ind))
    else
        return nothing
    end
end

end
