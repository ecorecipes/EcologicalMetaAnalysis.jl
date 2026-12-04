# Ecological effect-size calculator engine (parity with CRAN metafor::escalc)
# and Geary's normality diagnostic for log response ratios (Lajeunesse 2015).

"""
    VALID_EFFECT_MEASURES

Supported effect-size measures accepted by [`escalc`](@ref):

- `:lnRR` — Hedges, Gurevitch & Curtis (1999) log response ratio (`log(m1 / m2)`).
- `:lnRR_lajeunesse` — Lajeunesse (2015) small-sample bias-corrected log response ratio
  and second-order sampling variance.
- `:hedges_g` — Hedges' (1981) small-sample bias-corrected standardized mean difference
  using exact `J(df)` with unbiased (`vtype = :UB`, default) or large-sample
  (`vtype = :LS`) sampling variance.
- `:cohens_d` — Cohen's standardized mean difference with large-sample sampling variance.
- `:fishers_z` — Fisher's `r`-to-`z` transformed Pearson correlation (`atanh(r)`).
- `:log_or` — Log odds ratio from 2×2 contingency counts `(a, b, c, d)`.
- `:log_rr` — Log risk ratio from 2×2 contingency counts `(a, b, c, d)`.
- `:raw_mean` — Raw group mean `m` with variance `sd^2 / n`.
- `:raw_diff` — Raw mean difference `m1 - m2` with heteroscedastic variance
  `sd1^2 / n1 + sd2^2 / n2`.
- `:logit_prop` — Logit-transformed proportion `log(x / (n - x))`.
"""
const VALID_EFFECT_MEASURES = (
    :lnRR, :lnRR_lajeunesse, :hedges_g, :cohens_d, :fishers_z,
    :log_or, :log_rr, :raw_mean, :raw_diff, :logit_prop,
)

"""
    EffectSizeTable

Immutable table of computed study-level effect sizes `yi`, sampling variances `vi`,
sampling standard errors `sei = sqrt.(vi)`, and `study_labels`, returned by
[`escalc`](@ref).

Implements the `Tables.jl` row and column interfaces with columns
`(:study, :yi, :vi, :sei, :measure)`.

# Fields
- `measure::Symbol`: effect-size measure identifier from [`VALID_EFFECT_MEASURES`](@ref).
- `yi::Vector{Float64}`: study effect sizes.
- `vi::Vector{Float64}`: study sampling variances (strictly finite and nonnegative).
- `sei::Vector{Float64}`: study sampling standard errors (`sqrt.(vi)`).
- `study_labels::Vector{String}`: study identifiers.
"""
struct EffectSizeTable
    measure::Symbol
    yi::Vector{Float64}
    vi::Vector{Float64}
    sei::Vector{Float64}
    study_labels::Vector{String}

    function EffectSizeTable(
            measure::Symbol,
            yi::AbstractVector{<:Real},
            vi::AbstractVector{<:Real};
            study_labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing
        )
        measure in VALID_EFFECT_MEASURES ||
            throw(
            MetaAnalysisValidationError(
                "invalid effect-size measure :$measure; expected one of $VALID_EFFECT_MEASURES"
            )
        )
        k = length(yi)
        k >= 1 || throw(MetaAnalysisValidationError("at least one study is required"))
        length(vi) == k ||
            throw(
            MetaAnalysisValidationError(
                "yi length ($k) must equal vi length ($(length(vi)))"
            )
        )
        yv = Vector{Float64}(undef, k)
        vv = Vector{Float64}(undef, k)
        sv = Vector{Float64}(undef, k)
        @inbounds for i in 1:k
            y = Float64(yi[i])
            v = Float64(vi[i])
            isfinite(y) ||
                throw(MetaAnalysisValidationError("effect size yi[$i] is not finite: $y"))
            (isfinite(v) && v >= 0.0) ||
                throw(
                MetaAnalysisValidationError(
                    "sampling variance vi[$i] must be finite and nonnegative, got $v"
                )
            )
            yv[i] = y
            vv[i] = v
            sv[i] = sqrt(v)
        end
        labels = _normalize_study_labels(study_labels, k)
        return new(measure, yv, vv, sv, labels)
    end
end

function _normalize_study_labels(
        study_labels::Union{Nothing, AbstractVector{<:AbstractString}}, k::Int
    )::Vector{String}
    if study_labels === nothing
        return String["study_$i" for i in 1:k]
    end
    length(study_labels) == k ||
        throw(
        MetaAnalysisValidationError(
            "study_labels length ($(length(study_labels))) must equal number of studies ($k)"
        )
    )
    return String[String(s) for s in study_labels]
end

Base.length(t::EffectSizeTable) = length(t.yi)
Base.isempty(t::EffectSizeTable) = isempty(t.yi)

function Base.:(==)(a::EffectSizeTable, b::EffectSizeTable)
    return a.measure === b.measure &&
        a.yi == b.yi &&
        a.vi == b.vi &&
        a.sei == b.sei &&
        a.study_labels == b.study_labels
end

function Base.hash(t::EffectSizeTable, h::UInt)
    h = hash(t.measure, h)
    h = hash(t.yi, h)
    h = hash(t.vi, h)
    return hash(t.study_labels, h)
end

function Base.show(io::IO, t::EffectSizeTable)
    print(io, "EffectSizeTable(:", t.measure, ", k=", length(t.yi), ")")
    return nothing
end

const _ES_COLS = (:study, :yi, :vi, :sei, :measure)
const _ES_TYPES = (String, Float64, Float64, Float64, Symbol)

Tables.istable(::Type{EffectSizeTable}) = true
Tables.rowaccess(::Type{EffectSizeTable}) = true
Tables.columnaccess(::Type{EffectSizeTable}) = true
Tables.schema(::EffectSizeTable) = Tables.Schema(_ES_COLS, _ES_TYPES)

function Tables.columns(t::EffectSizeTable)
    return NamedTuple{_ES_COLS}(
        (
            copy(t.study_labels),
            copy(t.yi),
            copy(t.vi),
            copy(t.sei),
            fill(t.measure, length(t.yi)),
        )
    )
end

function Tables.rows(t::EffectSizeTable)
    k = length(t.yi)
    out = Vector{NamedTuple{_ES_COLS, Tuple{_ES_TYPES...}}}(undef, k)
    @inbounds for i in 1:k
        out[i] = NamedTuple{_ES_COLS}(
            (t.study_labels[i], t.yi[i], t.vi[i], t.sei[i], t.measure)
        )
    end
    return out
end

# Exact Hedges (1981) small-sample correction factor J(df).
function _hedges_j(df::Float64)::Float64
    df > 1.0 ||
        throw(MetaAnalysisValidationError("degrees of freedom df must exceed 1, got $df"))
    return exp(
        SpecialFunctions.loggamma(0.5 * df) -
            0.5 * log(0.5 * df) -
            SpecialFunctions.loggamma(0.5 * (df - 1.0))
    )
end

function _to_float_vec(x::AbstractVector{<:Real}, name::String)::Vector{Float64}
    v = Vector{Float64}(undef, length(x))
    @inbounds for i in eachindex(x)
        xi = Float64(x[i])
        isfinite(xi) ||
            throw(MetaAnalysisValidationError("$name[$i] must be finite, got $xi"))
        v[i] = xi
    end
    return v
end
_to_float_vec(x::Real, name::String)::Vector{Float64} = _to_float_vec([x], name)

function _require_arg(val, name::String, measure::Symbol)
    val === nothing &&
        throw(
        MetaAnalysisValidationError(
            "measure :$measure requires keyword argument `$name`"
        )
    )
    return _to_float_vec(val, name)
end

function _check_same_length(vecs::Tuple{Vararg{Vector{Float64}}}, names::Tuple{Vararg{String}})
    k = length(vecs[1])
    k >= 1 || throw(MetaAnalysisValidationError("input vectors must be non-empty"))
    for j in 2:length(vecs)
        length(vecs[j]) == k ||
            throw(
            MetaAnalysisValidationError(
                "$(names[j]) length ($(length(vecs[j]))) must match $(names[1]) length ($k)"
            )
        )
    end
    return k
end

"""
    z_to_r(z::Real) -> Float64
    z_to_r(z::AbstractVector{<:Real}) -> Vector{Float64}

Inverse Fisher's `z`-to-`r` transformation (`tanh(z)`), mapping back from Fisher's `z`
effect sizes or confidence/prediction interval bounds to Pearson correlation scale `(-1, 1)`.
"""
z_to_r(z::Real)::Float64 = tanh(Float64(z))
z_to_r(z::AbstractVector{<:Real})::Vector{Float64} = Float64[tanh(Float64(zi)) for zi in z]

"""
    escalc(measure::Symbol; kwargs...) -> EffectSizeTable

Compute study-level effect sizes `yi` and sampling variances `vi`, matching the canonical
formulas of CRAN `metafor::escalc` and ecological synthesis references.

# Supported Measures & Required Keyword Arguments
- `:lnRR` (Hedges et al. 1999): `m1, sd1, n1, m2, sd2, n2` (`m1, m2 > 0`). Optional
  `vtype = :LS` (`:LS` default first-order delta variance, or `:LS2` second-order).
- `:lnRR_lajeunesse` (Lajeunesse 2015): `m1, sd1, n1, m2, sd2, n2` (`m1, m2 > 0`).
  Applies Lajeunesse's small-sample bias correction to `yi` and second-order variance
  (`vtype = :LS2` default; `:LS` optional).
- `:hedges_g` (Hedges 1981, 1983): `m1, sd1, n1, m2, sd2, n2` (`n1 + n2 > 2`). Uses exact
  `J(df) = exp(loggamma(df/2) - log(sqrt(df/2)) - loggamma((df-1)/2))`. Optional
  `vtype = :UB` (exact Hedges unbiased variance, default; requires `df > 2`) or `:LS`
  (large-sample `1/n1 + 1/n2 + g^2 / (2*(n1 + n2))`).
- `:cohens_d`: `m1, sd1, n1, m2, sd2, n2` (`n1 + n2 > 2`).
- `:fishers_z`: `r, n` (`-1 < r < 1`, `n > 3`).
- `:log_or`: `a, b, c, d` (2×2 counts). Optional `add = 0.5`, `to = :only0`
  (`:only0`, `:all`, or `:none`).
- `:log_rr`: `a, b, c, d` (2×2 counts; `n1 = a + b`, `n2 = c + d`). Optional `add = 0.5`,
  `to = :only0`.
- `:raw_mean`: `m, sd, n` (or `m1, sd1, n1`).
- `:raw_diff`: `m1, sd1, n1, m2, sd2, n2`.
- `:logit_prop`: `x, n` (`0 <= x <= n`, `n > 0`). Optional `add = 0.5`, `to = :only0`.

All measures accept optional `study_labels::AbstractVector{<:AbstractString}`. Scalar
inputs are accepted as single-study vectors.
"""
function escalc(
        measure::Symbol;
        m1 = nothing, sd1 = nothing, n1 = nothing,
        m2 = nothing, sd2 = nothing, n2 = nothing,
        m = nothing, sd = nothing, n = nothing,
        r = nothing,
        a = nothing, b = nothing, c = nothing, d = nothing,
        x = nothing,
        vtype::Union{Nothing, Symbol} = nothing,
        add::Real = 0.5,
        to::Symbol = :only0,
        study_labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing
    )::EffectSizeTable
    measure in VALID_EFFECT_MEASURES ||
        throw(
        MetaAnalysisValidationError(
            "invalid effect-size measure :$measure; expected one of $VALID_EFFECT_MEASURES"
        )
    )
    add_f = Float64(add)
    (isfinite(add_f) && add_f >= 0.0) ||
        throw(MetaAnalysisValidationError("continuity correction `add` must be >= 0, got $add"))
    to in (:only0, :all, :none) ||
        throw(
        MetaAnalysisValidationError(
            "`to` must be :only0, :all, or :none; got :$to"
        )
    )

    if measure === :lnRR || measure === :lnRR_lajeunesse
        v_m1 = _require_arg(m1, "m1", measure)
        v_sd1 = _require_arg(sd1, "sd1", measure)
        v_n1 = _require_arg(n1, "n1", measure)
        v_m2 = _require_arg(m2, "m2", measure)
        v_sd2 = _require_arg(sd2, "sd2", measure)
        v_n2 = _require_arg(n2, "n2", measure)
        k = _check_same_length(
            (v_m1, v_sd1, v_n1, v_m2, v_sd2, v_n2),
            ("m1", "sd1", "n1", "m2", "sd2", "n2")
        )
        vt = vtype === nothing ? (measure === :lnRR_lajeunesse ? :LS2 : :LS) : vtype
        vt in (:LS, :LS2) ||
            throw(
            MetaAnalysisValidationError(
                "vtype for :$measure must be :LS or :LS2, got :$vt"
            )
        )
        yi = Vector{Float64}(undef, k)
        vi = Vector{Float64}(undef, k)
        @inbounds for i in 1:k
            (v_m1[i] > 0.0 && v_m2[i] > 0.0) ||
                throw(
                MetaAnalysisValidationError(
                    ":$measure requires strictly positive means m1[$i]=$(v_m1[i]), m2[$i]=$(v_m2[i])"
                )
            )
            (v_sd1[i] >= 0.0 && v_sd2[i] >= 0.0) ||
                throw(
                MetaAnalysisValidationError(
                    ":$measure requires nonnegative standard deviations at study $i"
                )
            )
            (v_n1[i] >= 1.0 && v_n2[i] >= 1.0) ||
                throw(
                MetaAnalysisValidationError(
                    ":$measure requires sample sizes >= 1 at study $i"
                )
            )
            c1 = (v_sd1[i]^2) / (v_n1[i] * v_m1[i]^2)
            c2 = (v_sd2[i]^2) / (v_n2[i] * v_m2[i]^2)
            if measure === :lnRR_lajeunesse
                yi[i] = log(v_m1[i] / v_m2[i]) + 0.5 * (c1 - c2)
            else
                yi[i] = log(v_m1[i] / v_m2[i])
            end
            vi[i] = vt === :LS2 ? (c1 + c2 + 0.5 * (c1^2 + c2^2)) : (c1 + c2)
        end
        return EffectSizeTable(measure, yi, vi; study_labels)

    elseif measure === :hedges_g || measure === :cohens_d
        v_m1 = _require_arg(m1, "m1", measure)
        v_sd1 = _require_arg(sd1, "sd1", measure)
        v_n1 = _require_arg(n1, "n1", measure)
        v_m2 = _require_arg(m2, "m2", measure)
        v_sd2 = _require_arg(sd2, "sd2", measure)
        v_n2 = _require_arg(n2, "n2", measure)
        k = _check_same_length(
            (v_m1, v_sd1, v_n1, v_m2, v_sd2, v_n2),
            ("m1", "sd1", "n1", "m2", "sd2", "n2")
        )
        vt = vtype === nothing ? (measure === :hedges_g ? :UB : :LS) : vtype
        vt in (:UB, :LS) ||
            throw(
            MetaAnalysisValidationError(
                "vtype for :$measure must be :UB or :LS, got :$vt"
            )
        )
        yi = Vector{Float64}(undef, k)
        vi = Vector{Float64}(undef, k)
        @inbounds for i in 1:k
            (v_sd1[i] >= 0.0 && v_sd2[i] >= 0.0) ||
                throw(
                MetaAnalysisValidationError(
                    ":$measure requires nonnegative standard deviations at study $i"
                )
            )
            (v_n1[i] >= 1.0 && v_n2[i] >= 1.0) ||
                throw(
                MetaAnalysisValidationError(
                    ":$measure requires sample sizes >= 1 at study $i"
                )
            )
            df = v_n1[i] + v_n2[i] - 2.0
            df > 1.0 ||
                throw(
                MetaAnalysisValidationError(
                    ":$measure requires n1 + n2 > 3 at study $i (df = $df)"
                )
            )
            sp2 = ((v_n1[i] - 1.0) * v_sd1[i]^2 + (v_n2[i] - 1.0) * v_sd2[i]^2) / df
            sp2 > 0.0 ||
                throw(
                MetaAnalysisValidationError(
                    "pooled variance must be strictly positive at study $i"
                )
            )
            d_raw = (v_m1[i] - v_m2[i]) / sqrt(sp2)
            inv_n = 1.0 / v_n1[i] + 1.0 / v_n2[i]
            if measure === :hedges_g
                J = _hedges_j(df)
                g = J * d_raw
                yi[i] = g
                if vt === :UB
                    df > 2.0 ||
                        throw(
                        MetaAnalysisValidationError(
                            "unbiased Hedges' g variance requires n1 + n2 > 4 (df > 2) at study $i"
                        )
                    )
                    vi[i] = inv_n + (1.0 - (df - 2.0) / (df * J^2)) * g^2
                else
                    vi[i] = inv_n + g^2 / (2.0 * (v_n1[i] + v_n2[i]))
                end
            else
                yi[i] = d_raw
                vi[i] = inv_n + d_raw^2 / (2.0 * (v_n1[i] + v_n2[i]))
            end
        end
        return EffectSizeTable(measure, yi, vi; study_labels)

    elseif measure === :fishers_z
        v_r = _require_arg(r, "r", measure)
        v_n = _require_arg(n, "n", measure)
        k = _check_same_length((v_r, v_n), ("r", "n"))
        yi = Vector{Float64}(undef, k)
        vi = Vector{Float64}(undef, k)
        @inbounds for i in 1:k
            (-1.0 < v_r[i] < 1.0) ||
                throw(
                MetaAnalysisValidationError(
                    ":fishers_z requires -1 < r[$i] < 1, got $(v_r[i])"
                )
            )
            v_n[i] > 3.0 ||
                throw(
                MetaAnalysisValidationError(
                    ":fishers_z requires n[$i] > 3, got $(v_n[i])"
                )
            )
            yi[i] = atanh(v_r[i])
            vi[i] = 1.0 / (v_n[i] - 3.0)
        end
        return EffectSizeTable(measure, yi, vi; study_labels)

    elseif measure === :log_or || measure === :log_rr
        v_a = _require_arg(a, "a", measure)
        v_b = _require_arg(b, "b", measure)
        v_c = _require_arg(c, "c", measure)
        v_d = _require_arg(d, "d", measure)
        k = _check_same_length((v_a, v_b, v_c, v_d), ("a", "b", "c", "d"))
        yi = Vector{Float64}(undef, k)
        vi = Vector{Float64}(undef, k)
        @inbounds for i in 1:k
            (v_a[i] >= 0.0 && v_b[i] >= 0.0 && v_c[i] >= 0.0 && v_d[i] >= 0.0) ||
                throw(
                MetaAnalysisValidationError(
                    ":$measure requires nonnegative 2×2 counts at study $i"
                )
            )
            has_zero = (v_a[i] == 0.0 || v_b[i] == 0.0 || v_c[i] == 0.0 || v_d[i] == 0.0)
            delta = (to === :all || (to === :only0 && has_zero)) ? add_f : 0.0
            ai = v_a[i] + delta
            bi = v_b[i] + delta
            ci = v_c[i] + delta
            di = v_d[i] + delta
            (ai > 0.0 && bi > 0.0 && ci > 0.0 && di > 0.0) ||
                throw(
                MetaAnalysisValidationError(
                    ":$measure has zero cell at study $i after continuity adjustment"
                )
            )
            if measure === :log_or
                yi[i] = log((ai * di) / (bi * ci))
                vi[i] = 1.0 / ai + 1.0 / bi + 1.0 / ci + 1.0 / di
            else
                n1i = ai + bi
                n2i = ci + di
                yi[i] = log((ai / n1i) / (ci / n2i))
                vi[i] = 1.0 / ai - 1.0 / n1i + 1.0 / ci - 1.0 / n2i
            end
        end
        return EffectSizeTable(measure, yi, vi; study_labels)

    elseif measure === :raw_mean
        m_arg = m === nothing ? m1 : m
        sd_arg = sd === nothing ? sd1 : sd
        n_arg = n === nothing ? n1 : n
        v_m = _require_arg(m_arg, "m", measure)
        v_sd = _require_arg(sd_arg, "sd", measure)
        v_n = _require_arg(n_arg, "n", measure)
        k = _check_same_length((v_m, v_sd, v_n), ("m", "sd", "n"))
        yi = Vector{Float64}(undef, k)
        vi = Vector{Float64}(undef, k)
        @inbounds for i in 1:k
            v_sd[i] >= 0.0 ||
                throw(MetaAnalysisValidationError(":raw_mean requires sd[$i] >= 0"))
            v_n[i] >= 1.0 ||
                throw(MetaAnalysisValidationError(":raw_mean requires n[$i] >= 1"))
            yi[i] = v_m[i]
            vi[i] = (v_sd[i]^2) / v_n[i]
        end
        return EffectSizeTable(measure, yi, vi; study_labels)

    elseif measure === :raw_diff
        v_m1 = _require_arg(m1, "m1", measure)
        v_sd1 = _require_arg(sd1, "sd1", measure)
        v_n1 = _require_arg(n1, "n1", measure)
        v_m2 = _require_arg(m2, "m2", measure)
        v_sd2 = _require_arg(sd2, "sd2", measure)
        v_n2 = _require_arg(n2, "n2", measure)
        k = _check_same_length(
            (v_m1, v_sd1, v_n1, v_m2, v_sd2, v_n2),
            ("m1", "sd1", "n1", "m2", "sd2", "n2")
        )
        yi = Vector{Float64}(undef, k)
        vi = Vector{Float64}(undef, k)
        @inbounds for i in 1:k
            (v_sd1[i] >= 0.0 && v_sd2[i] >= 0.0) ||
                throw(MetaAnalysisValidationError(":raw_diff requires nonnegative SDs at study $i"))
            (v_n1[i] >= 1.0 && v_n2[i] >= 1.0) ||
                throw(MetaAnalysisValidationError(":raw_diff requires sample sizes >= 1 at study $i"))
            yi[i] = v_m1[i] - v_m2[i]
            vi[i] = (v_sd1[i]^2) / v_n1[i] + (v_sd2[i]^2) / v_n2[i]
        end
        return EffectSizeTable(measure, yi, vi; study_labels)

    else # :logit_prop
        v_x = _require_arg(x, "x", measure)
        v_n = _require_arg(n, "n", measure)
        k = _check_same_length((v_x, v_n), ("x", "n"))
        yi = Vector{Float64}(undef, k)
        vi = Vector{Float64}(undef, k)
        @inbounds for i in 1:k
            (v_n[i] > 0.0 && 0.0 <= v_x[i] <= v_n[i]) ||
                throw(
                MetaAnalysisValidationError(
                    ":logit_prop requires 0 <= x[$i] <= n[$i] with n[$i] > 0"
                )
            )
            has_zero = (v_x[i] == 0.0 || v_x[i] == v_n[i])
            delta = (to === :all || (to === :only0 && has_zero)) ? add_f : 0.0
            xi = v_x[i] + delta
            qi = (v_n[i] - v_x[i]) + delta
            (xi > 0.0 && qi > 0.0) ||
                throw(
                MetaAnalysisValidationError(
                    ":logit_prop has zero count at study $i after continuity adjustment"
                )
            )
            yi[i] = log(xi / qi)
            vi[i] = 1.0 / xi + 1.0 / qi
        end
        return EffectSizeTable(measure, yi, vi; study_labels)
    end
end

"""
    GearyCheckResult

Result of Geary's small-sample normality check for log response ratios
(Hedges et al. 1999; Lajeunesse 2015), returned by [`geary_check`](@ref).

# Fields
- `method::Symbol`: `:lajeunesse` or `:hedges`.
- `threshold::Float64`: minimum diagnostic value considered safe for normal approximation
  (conventionally `3.0`).
- `scores::Vector{Float64}`: per-study diagnostic score (for two-group calls, the minimum
  of treatment and control group scores).
- `passed::Vector{Bool}`: whether each study meets `scores[i] >= threshold`.
- `failing_indices::Vector{Int}`: 1-based indices of studies failing the diagnostic.
- `pass_rate::Float64`: fraction of studies passing (`mean(passed)`).
"""
struct GearyCheckResult
    method::Symbol
    threshold::Float64
    scores::Vector{Float64}
    passed::Vector{Bool}
    failing_indices::Vector{Int}
    pass_rate::Float64
end

function Base.show(io::IO, g::GearyCheckResult)
    n_pass = count(g.passed)
    print(
        io, "GearyCheckResult(:", g.method, ", threshold=", g.threshold,
        ", passed=", n_pass, "/", length(g.passed), ")"
    )
    return nothing
end

function _geary_score(m::Float64, sd::Float64, n::Float64, method::Symbol)::Float64
    m > 0.0 || throw(MetaAnalysisValidationError("geary_check requires m > 0, got $m"))
    sd > 0.0 || throw(MetaAnalysisValidationError("geary_check requires sd > 0, got $sd"))
    n >= 1.0 || throw(MetaAnalysisValidationError("geary_check requires n >= 1, got $n"))
    if method === :lajeunesse
        return (m / sd) * (4.0 * n^1.5) / (1.0 + 4.0 * n)
    elseif method === :hedges
        return (m / sd) * sqrt(n)
    end
    throw(
        MetaAnalysisValidationError(
            "geary_check method must be :lajeunesse or :hedges, got :$method"
        )
    )
end

"""
    geary_check(m, sd, n; threshold = 3.0, method = :lajeunesse) -> GearyCheckResult
    geary_check(m1, sd1, n1, m2, sd2, n2; threshold = 3.0, method = :lajeunesse) -> GearyCheckResult

Evaluate Geary's normality diagnostic for log response ratio (`:lnRR`) studies.

- `method = :lajeunesse` (default; Lajeunesse 2015, *Ecology* 96:2056–2063, Eq. 5):
  `(m / sd) * (4 * n^(3/2)) / (1 + 4 * n) >= threshold`.
- `method = :hedges` (Hedges et al. 1999): `(m / sd) * sqrt(n) >= threshold`.

In the two-group form, each study's score is the minimum of its treatment and control
group diagnostics, so a study passes only when both arms satisfy the criterion.
"""
function geary_check(
        m::AbstractVector{<:Real},
        sd::AbstractVector{<:Real},
        n::AbstractVector{<:Real};
        threshold::Real = 3.0,
        method::Symbol = :lajeunesse
    )::GearyCheckResult
    vm = _to_float_vec(m, "m")
    vsd = _to_float_vec(sd, "sd")
    vn = _to_float_vec(n, "n")
    k = _check_same_length((vm, vsd, vn), ("m", "sd", "n"))
    th = Float64(threshold)
    (isfinite(th) && th > 0.0) ||
        throw(MetaAnalysisValidationError("threshold must be positive and finite, got $threshold"))
    scores = Vector{Float64}(undef, k)
    passed = Vector{Bool}(undef, k)
    failing = Int[]
    @inbounds for i in 1:k
        s = _geary_score(vm[i], vsd[i], vn[i], method)
        scores[i] = s
        ok = s >= th
        passed[i] = ok
        ok || push!(failing, i)
    end
    return GearyCheckResult(method, th, scores, passed, failing, count(passed) / k)
end

function geary_check(
        m1::AbstractVector{<:Real},
        sd1::AbstractVector{<:Real},
        n1::AbstractVector{<:Real},
        m2::AbstractVector{<:Real},
        sd2::AbstractVector{<:Real},
        n2::AbstractVector{<:Real};
        threshold::Real = 3.0,
        method::Symbol = :lajeunesse
    )::GearyCheckResult
    vm1 = _to_float_vec(m1, "m1")
    vsd1 = _to_float_vec(sd1, "sd1")
    vn1 = _to_float_vec(n1, "n1")
    vm2 = _to_float_vec(m2, "m2")
    vsd2 = _to_float_vec(sd2, "sd2")
    vn2 = _to_float_vec(n2, "n2")
    k = _check_same_length(
        (vm1, vsd1, vn1, vm2, vsd2, vn2),
        ("m1", "sd1", "n1", "m2", "sd2", "n2")
    )
    th = Float64(threshold)
    (isfinite(th) && th > 0.0) ||
        throw(MetaAnalysisValidationError("threshold must be positive and finite, got $threshold"))
    scores = Vector{Float64}(undef, k)
    passed = Vector{Bool}(undef, k)
    failing = Int[]
    @inbounds for i in 1:k
        s = min(
            _geary_score(vm1[i], vsd1[i], vn1[i], method),
            _geary_score(vm2[i], vsd2[i], vn2[i], method)
        )
        scores[i] = s
        ok = s >= th
        passed[i] = ok
        ok || push!(failing, i)
    end
    return GearyCheckResult(method, th, scores, passed, failing, count(passed) / k)
end
