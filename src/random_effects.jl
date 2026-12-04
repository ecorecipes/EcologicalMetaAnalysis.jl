# Fixed- and random-effects univariate meta-analysis (FE, DL, REML, ML, PM, SJ, HE),
# Knapp-Hartung / HKSJ adjustment, Viechtbauer (2007) Q-profile tau^2 confidence intervals,
# Higgins-Thompson-Spiegelhalter & metafor site-level prediction intervals, leave-one-out
# sensitivity, and Viechtbauer-Cheung (2010) influence & Baujat diagnostics.

"""
    VALID_META_METHODS

Supported heterogeneity variance (`tau2`) estimation methods for
[`fit_meta_analysis`](@ref) and [`fit_meta_regression`](@ref):

- `:FE` — Fixed-effect (common-effect) model (`tau2 = 0`).
- `:DL` — DerSimonian & Laird (1986) method-of-moments estimator.
- `:REML` — Restricted maximum likelihood (Viechtbauer 2005).
- `:ML` — Maximum likelihood.
- `:PM` — Paule & Mandel (1982) empirical Bayes generalized-Q estimator.
- `:SJ` — Sidik & Jonkman (2005) two-step weighted variance estimator.
- `:HE` — Hedges (1983) unweighted method-of-moments estimator.
"""
const VALID_META_METHODS = (:FE, :DL, :REML, :ML, :PM, :SJ, :HE)

# Pure safeguarded Brent root finder on [a, b] where f(a) and f(b) have opposite signs.
function _brent_root(
        f::F, a_in::Float64, b_in::Float64;
        tol::Float64 = 1.0e-13, maxiter::Int = 200
    )::Float64 where {F}
    a = a_in
    b = b_in
    fa = f(a)
    fb = f(b)
    if abs(fa) <= tol
        return a
    elseif abs(fb) <= tol
        return b
    end
    fa * fb <= 0.0 ||
        throw(MetaAnalysisValidationError("root bracket [$a, $b] does not straddle zero"))
    c = a
    fc = fa
    d = b - a
    e = d
    for _ in 1:maxiter
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0)
            c = a
            fc = fa
            d = b - a
            e = d
        end
        if abs(fc) < abs(fb)
            a = b
            b = c
            c = a
            fa = fb
            fb = fc
            fc = fa
        end
        tol1 = 2.0 * eps(Float64) * abs(b) + 0.5 * tol
        xm = 0.5 * (c - b)
        if abs(xm) <= tol1 || fb == 0.0
            return b
        end
        if abs(e) >= tol1 && abs(fa) > abs(fb)
            s = fb / fa
            if a == c
                p = 2.0 * xm * s
                q = 1.0 - s
            else
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            end
            if p > 0.0
                q = -q
            else
                p = -p
            end
            if 2.0 * p < min(3.0 * xm * q - abs(tol1 * q), abs(e * q))
                e = d
                d = p / q
            else
                d = xm
                e = d
            end
        else
            d = xm
            e = d
        end
        a = b
        fa = fb
        if abs(d) > tol1
            b += d
        else
            b += xm >= 0.0 ? tol1 : -tol1
        end
        fb = f(b)
    end
    return b
end

function _validate_yi_vi(
        yi::AbstractVector{<:Real}, vi::AbstractVector{<:Real}; min_k::Int = 1
    )::Tuple{Vector{Float64}, Vector{Float64}}
    k = length(yi)
    k >= min_k ||
        throw(
        MetaAnalysisValidationError(
            "at least $min_k study/studies required, got $k"
        )
    )
    length(vi) == k ||
        throw(
        MetaAnalysisValidationError(
            "yi length ($k) must equal vi length ($(length(vi)))"
        )
    )
    yv = Vector{Float64}(undef, k)
    vv = Vector{Float64}(undef, k)
    @inbounds for i in 1:k
        y = Float64(yi[i])
        v = Float64(vi[i])
        isfinite(y) ||
            throw(MetaAnalysisValidationError("yi[$i] must be finite, got $y"))
        (isfinite(v) && v > 0.0) ||
            throw(
            MetaAnalysisValidationError(
                "sampling variance vi[$i] must be strictly positive and finite, got $v"
            )
        )
        yv[i] = y
        vv[i] = v
    end
    return yv, vv
end

function _validate_level(level::Real)::Float64
    lf = Float64(level)
    (isfinite(lf) && 0.0 < lf < 1.0) ||
        throw(MetaAnalysisValidationError("confidence level must lie in (0, 1), got $level"))
    return lf
end

# Core weighted sufficient statistics at a given tau2 >= 0.
function _uni_stats(yi::Vector{Float64}, vi::Vector{Float64}, tau2::Float64)
    k = length(yi)
    s1 = 0.0
    sy = 0.0
    @inbounds for i in 1:k
        wi = 1.0 / (vi[i] + tau2)
        s1 += wi
        sy += wi * yi[i]
    end
    mu = sy / s1
    q = 0.0
    s2 = 0.0
    s3 = 0.0
    w2r2 = 0.0
    logdet_v = 0.0
    @inbounds for i in 1:k
        vt = vi[i] + tau2
        wi = 1.0 / vt
        ri = yi[i] - mu
        q += wi * ri * ri
        w2 = wi * wi
        s2 += w2
        s3 += w2 * wi
        w2r2 += w2 * ri * ri
        logdet_v += log(vt)
    end
    return (; mu, q, s1, s2, s3, w2r2, logdet_v)
end

function _uni_reml_ll(yi::Vector{Float64}, vi::Vector{Float64}, tau2::Float64)::Float64
    k = length(yi)
    st = _uni_stats(yi, vi, tau2)
    return -0.5 * (k - 1) * log(2.0 * pi) + 0.5 * log(Float64(k)) -
        0.5 * st.logdet_v - 0.5 * log(st.s1) - 0.5 * st.q
end

function _uni_ml_ll(yi::Vector{Float64}, vi::Vector{Float64}, tau2::Float64)::Float64
    k = length(yi)
    st = _uni_stats(yi, vi, tau2)
    return -0.5 * k * log(2.0 * pi) - 0.5 * st.logdet_v - 0.5 * st.q
end

function _uni_q_at(yi::Vector{Float64}, vi::Vector{Float64}, tau2::Float64)::Float64
    return _uni_stats(yi, vi, tau2).q
end

function _estimate_tau2_dl(yi::Vector{Float64}, vi::Vector{Float64})::Float64
    k = length(yi)
    k <= 1 && return 0.0
    st = _uni_stats(yi, vi, 0.0)
    c = st.s1 - st.s2 / st.s1
    c <= 0.0 && return 0.0
    return max(0.0, (st.q - (k - 1)) / c)
end

function _estimate_tau2_he(yi::Vector{Float64}, vi::Vector{Float64})::Float64
    k = length(yi)
    k <= 1 && return 0.0
    ybar = Statistics.mean(yi)
    ss = 0.0
    @inbounds for i in 1:k
        d = yi[i] - ybar
        ss += d * d
    end
    return max(0.0, ss / (k - 1) - Statistics.mean(vi))
end

function _estimate_tau2_sj(yi::Vector{Float64}, vi::Vector{Float64})::Float64
    k = length(yi)
    k <= 1 && return 0.0
    ybar = Statistics.mean(yi)
    ss = 0.0
    @inbounds for i in 1:k
        d = yi[i] - ybar
        ss += d * d
    end
    tau2_0 = ss / k
    tau2_0 <= 0.0 && return 0.0
    sw = 0.0
    swy = 0.0
    @inbounds for i in 1:k
        wi = 1.0 / (vi[i] / tau2_0 + 1.0)
        sw += wi
        swy += wi * yi[i]
    end
    mu_sj = swy / sw
    num = 0.0
    @inbounds for i in 1:k
        wi = 1.0 / (vi[i] / tau2_0 + 1.0)
        d = yi[i] - mu_sj
        num += wi * d * d
    end
    return max(0.0, num / (k - 1))
end

function _bracket_q_target(
        yi::Vector{Float64}, vi::Vector{Float64}, target::Float64, tau2_hint::Float64
    )::Float64
    hi = max(1.0, 2.0 * tau2_hint, 2.0 * Statistics.var(yi; corrected = false))
    for _ in 1:80
        _uni_q_at(yi, vi, hi) < target && return hi
        hi *= 2.0
    end
    return hi
end

function _estimate_tau2_pm(yi::Vector{Float64}, vi::Vector{Float64})::Float64
    k = length(yi)
    k <= 1 && return 0.0
    target = Float64(k - 1)
    q0 = _uni_q_at(yi, vi, 0.0)
    q0 <= target && return 0.0
    hi = _bracket_q_target(yi, vi, target, _estimate_tau2_dl(yi, vi))
    f = t -> _uni_q_at(yi, vi, t) - target
    return max(0.0, _brent_root(f, 0.0, hi; tol = 1.0e-13))
end

function _estimate_tau2_likelihood(
        yi::Vector{Float64}, vi::Vector{Float64}, is_reml::Bool
    )::Float64
    k = length(yi)
    k <= 1 && return 0.0

    # Safeguarded Fisher scoring with exact log-likelihood backtracking
    tau2 = max(0.0, _estimate_tau2_dl(yi, vi))
    if tau2 == 0.0
        # Probe small positive value in case DL is 0 while MLE/REML is slightly positive
        st0 = _uni_stats(yi, vi, 0.0)
        score0 = is_reml ?
            0.5 * (st0.w2r2 - (st0.s1 - st0.s2 / st0.s1)) :
            0.5 * (st0.w2r2 - st0.s1)
        if score0 > 0.0
            tau2 = max(1.0e-6, 0.1 * Statistics.median(vi))
        end
    end

    ll_fn(t) = is_reml ? _uni_reml_ll(yi, vi, t) : _uni_ml_ll(yi, vi, t)

    for _ in 1:200
        st = _uni_stats(yi, vi, tau2)
        score = is_reml ?
            0.5 * (st.w2r2 - (st.s1 - st.s2 / st.s1)) :
            0.5 * (st.w2r2 - st.s1)
        info = is_reml ?
            0.5 * (st.s2 - 2.0 * st.s3 / st.s1 + (st.s2 / st.s1)^2) :
            0.5 * st.s2
        if tau2 == 0.0 && score <= 0.0
            break
        end
        if info <= 0.0
            break
        end
        step = score / info
        if abs(step) <= 1.0e-12 * (1.0 + tau2)
            tau2 = max(0.0, tau2 + step)
            break
        end
        ll_cur = ll_fn(tau2)
        alpha = 1.0
        accepted = false
        for _ in 1:30
            cand = max(0.0, tau2 + alpha * step)
            if ll_fn(cand) >= ll_cur - 1.0e-15
                tau2 = cand
                accepted = true
                break
            end
            alpha *= 0.5
        end
        accepted || break
    end

    # Confirm global optimum on [0, upper] with Brent optimization
    ll_best = ll_fn(tau2)
    t_best = tau2
    ll0 = ll_fn(0.0)
    if ll0 > ll_best
        ll_best = ll0
        t_best = 0.0
    end
    upper = max(1.0, 10.0 * max(t_best, _estimate_tau2_he(yi, vi), Statistics.var(yi)))
    res = Optim.optimize(t -> -ll_fn(t), 0.0, upper, Optim.Brent(); abs_tol = 1.0e-13)
    t_opt = Optim.minimizer(res)
    ll_opt = ll_fn(t_opt)
    if ll_opt > ll_best
        t_best = t_opt
    end
    # Clean snap to zero when boundary achieves equal or higher log-likelihood
    if ll_fn(0.0) >= ll_fn(t_best) - 1.0e-15
        t_best = 0.0
    end
    return max(0.0, t_best)
end

function _q_profile_tau2_ci(
        yi::Vector{Float64}, vi::Vector{Float64}, tau2::Float64, level::Float64
    )::Tuple{Float64, Float64}
    k = length(yi)
    k <= 1 && return (0.0, 0.0)
    alpha = 1.0 - level
    chi2 = Distributions.Chisq(k - 1)
    q_hi = Distributions.quantile(chi2, 1.0 - 0.5 * alpha)
    q_lo = Distributions.quantile(chi2, 0.5 * alpha)
    q0 = _uni_q_at(yi, vi, 0.0)

    lb = if q0 <= q_hi
        0.0
    else
        hi_lb = _bracket_q_target(yi, vi, q_hi, max(tau2, 1.0e-4))
        max(0.0, _brent_root(t -> _uni_q_at(yi, vi, t) - q_hi, 0.0, hi_lb; tol = 1.0e-12))
    end

    ub = if q0 <= q_lo
        0.0
    else
        hi_ub = _bracket_q_target(yi, vi, q_lo, max(tau2, lb, 1.0e-4))
        max(lb, _brent_root(t -> _uni_q_at(yi, vi, t) - q_lo, 0.0, hi_ub; tol = 1.0e-12))
    end
    return (lb, ub)
end

"""
    MetaAnalysisResult

Immutable result of a fixed- or random-effects univariate meta-analysis fitted by
[`fit_meta_analysis`](@ref).

# Key Fields
- `method::Symbol`: heterogeneity estimator from [`VALID_META_METHODS`](@ref).
- `hksj::Bool`: whether Hartung–Knapp–Sidik–Jonkman (`t_{k-1}`) variance adjustment was
  applied.
- `level::Float64`: nominal confidence level (default `0.95`).
- `k::Int`: number of studies.
- `yi::Vector{Float64}`, `vi::Vector{Float64}`, `study_labels::Vector{String}`: study data.
- `mu::Float64`: pooled mean effect estimate.
- `se::Float64`: standard error of `mu`.
- `ci_lower::Float64`, `ci_upper::Float64`: confidence interval bounds for the grand mean `mu`.
- `z_or_t::Float64`, `df::Float64`, `pval::Float64`: test statistic (`z` or `t`),
  degrees of freedom (`Inf` for normal, `k - 1` for HKSJ), and two-sided p-value.
- `Q::Float64`, `Q_df::Int`, `Q_pval::Float64`: Cochran's heterogeneity statistic, degrees
  of freedom (`k - 1`), and chi-squared p-value.
- `tau2::Float64`, `tau::Float64`: estimated between-study variance and standard deviation.
- `tau2_ci::Tuple{Float64, Float64}`: Viechtbauer (2007) Q-profile confidence interval for
  `tau2`.
- `I2::Float64`: heterogeneity proportion in `[0, 1]` (`tau2 / (tau2 + s2_typical)` for RE,
  `max(0, (Q - Q_df) / Q)` for FE; equals `metafor`'s `I2 / 100` and `statsmodels`'s `i2`).
- `H2::Float64`: heterogeneity ratio (`(tau2 + s2_typical) / s2_typical` for RE,
  `max(1, Q / Q_df)` for FE).
- `weights::Vector{Float64}`: normalized study weights summing to `1`.
- `raw_weights::Vector{Float64}`: unnormalized inverse-variance weights `1 / (vi + tau2)`.
- `loglik::Float64`: model log-likelihood (REML log-likelihood for `:REML`, ML log-likelihood
  otherwise).
"""
struct MetaAnalysisResult
    method::Symbol
    hksj::Bool
    level::Float64
    k::Int
    yi::Vector{Float64}
    vi::Vector{Float64}
    study_labels::Vector{String}
    mu::Float64
    se::Float64
    ci_lower::Float64
    ci_upper::Float64
    z_or_t::Float64
    df::Float64
    pval::Float64
    Q::Float64
    Q_df::Int
    Q_pval::Float64
    tau2::Float64
    tau::Float64
    tau2_ci::Tuple{Float64, Float64}
    I2::Float64
    H2::Float64
    weights::Vector{Float64}
    raw_weights::Vector{Float64}
    loglik::Float64
end

function Base.show(io::IO, r::MetaAnalysisResult)
    print(
        io, "MetaAnalysisResult(:", r.method,
        r.hksj ? ", hksj=true" : "",
        ", k=", r.k,
        ", mu=", round(r.mu; sigdigits = 4),
        " ± ", round(r.se; sigdigits = 4),
        ", tau2=", round(r.tau2; sigdigits = 4),
        ", I2=", round(100.0 * r.I2; digits = 1), "%)"
    )
    return nothing
end

"""
    fit_meta_analysis(yi, vi; method = :REML, hksj = false, level = 0.95,
                      study_labels = nothing, compute_tau2_ci = true) -> MetaAnalysisResult
    fit_meta_analysis(tbl::EffectSizeTable; kwargs...) -> MetaAnalysisResult

Fit a fixed-effect (`:FE`) or random-effects (`:DL`, `:REML`, `:ML`, `:PM`, `:SJ`, `:HE`)
univariate meta-analysis, matching CRAN `metafor::rma.uni`, `meta::metagen`, and Python
`statsmodels.stats.meta_analysis.combine_effects`.

- Set `hksj = true` to apply the Hartung–Knapp–Sidik–Jonkman (`knha`) variance scaling
  and `t_{k-1}` reference distribution (requires `k >= 2` and random-effects model; for
  `:FE` with `hksj = true`, applies multiplicative dispersion scaling matching
  `metafor::rma.uni(..., method = "FE", test = "knha")`).
- Set `compute_tau2_ci = false` to skip the Viechtbauer (2007) Q-profile confidence
  interval for `tau2` (useful inside tight resampling loops).
"""
function fit_meta_analysis(
        yi::AbstractVector{<:Real},
        vi::AbstractVector{<:Real};
        method::Symbol = :REML,
        hksj::Bool = false,
        level::Real = 0.95,
        study_labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
        compute_tau2_ci::Bool = true
    )::MetaAnalysisResult
    method in VALID_META_METHODS ||
        throw(
        MetaAnalysisValidationError(
            "invalid method :$method; expected one of $VALID_META_METHODS"
        )
    )
    lvl = _validate_level(level)
    yv, vv = _validate_yi_vi(yi, vi; min_k = 1)
    k = length(yv)
    if hksj && k < 2
        throw(MetaAnalysisValidationError("hksj = true requires at least 2 studies, got $k"))
    end
    labels = _normalize_study_labels(study_labels, k)

    # Cochran's Q under FE
    st0 = _uni_stats(yv, vv, 0.0)
    Q = st0.q
    Q_df = max(0, k - 1)
    Q_pval = Q_df > 0 ? Distributions.ccdf(Distributions.Chisq(Q_df), Q) : 1.0

    # Estimate tau^2
    tau2 = if method === :FE || k <= 1
        0.0
    elseif method === :DL
        _estimate_tau2_dl(yv, vv)
    elseif method === :HE
        _estimate_tau2_he(yv, vv)
    elseif method === :SJ
        _estimate_tau2_sj(yv, vv)
    elseif method === :PM
        _estimate_tau2_pm(yv, vv)
    elseif method === :REML
        _estimate_tau2_likelihood(yv, vv, true)
    else # :ML
        _estimate_tau2_likelihood(yv, vv, false)
    end
    tau = sqrt(tau2)

    st = _uni_stats(yv, vv, tau2)
    mu = st.mu
    raw_w = Float64[1.0 / (vv[i] + tau2) for i in 1:k]
    w_sum = st.s1
    norm_w = Float64[raw_w[i] / w_sum for i in 1:k]

    se_base = sqrt(1.0 / w_sum)
    if hksj
        q_hksj = st.q / (k - 1)
        se = sqrt(q_hksj / w_sum)
        df = Float64(k - 1)
        dist = Distributions.TDist(k - 1)
        crit = Distributions.quantile(dist, 1.0 - 0.5 * (1.0 - lvl))
        z_or_t = se > 0.0 ? mu / se : (mu == 0.0 ? 0.0 : sign(mu) * Inf)
        pval = isfinite(z_or_t) ? 2.0 * Distributions.ccdf(dist, abs(z_or_t)) : 0.0
    else
        se = se_base
        df = Inf
        dist = Distributions.Normal()
        crit = Distributions.quantile(dist, 1.0 - 0.5 * (1.0 - lvl))
        z_or_t = se > 0.0 ? mu / se : (mu == 0.0 ? 0.0 : sign(mu) * Inf)
        pval = isfinite(z_or_t) ? 2.0 * Distributions.ccdf(dist, abs(z_or_t)) : 0.0
    end
    ci_lower = mu - crit * se
    ci_upper = mu + crit * se

    # I^2 (proportion in [0, 1]) and H^2
    if k <= 1
        I2 = 0.0
        H2 = 1.0
    elseif method === :FE
        I2 = Q > Q_df ? (Q - Q_df) / Q : 0.0
        H2 = max(1.0, Q / Q_df)
    else
        c_typ = st0.s1 - st0.s2 / st0.s1
        s2_typ = c_typ > 0.0 ? (k - 1) / c_typ : 0.0
        if tau2 + s2_typ > 0.0
            I2 = tau2 / (tau2 + s2_typ)
            H2 = (tau2 + s2_typ) / s2_typ
        else
            I2 = 0.0
            H2 = 1.0
        end
    end

    tau2_ci = if compute_tau2_ci && method !== :FE && k >= 2
        _q_profile_tau2_ci(yv, vv, tau2, lvl)
    else
        (0.0, 0.0)
    end

    loglik = method === :REML ? _uni_reml_ll(yv, vv, tau2) : _uni_ml_ll(yv, vv, tau2)

    return MetaAnalysisResult(
        method, hksj, lvl, k, yv, vv, labels,
        mu, se, ci_lower, ci_upper, z_or_t, df, pval,
        Q, Q_df, Q_pval, tau2, tau, tau2_ci, I2, H2,
        norm_w, raw_w, loglik
    )
end

function fit_meta_analysis(tbl::EffectSizeTable; kwargs...)::MetaAnalysisResult
    return fit_meta_analysis(tbl.yi, tbl.vi; study_labels = tbl.study_labels, kwargs...)
end

"""
    PredictionInterval

Site-level prediction interval for the true effect in a new ecological site or study,
returned by [`prediction_interval`](@ref).

Unlike the grand-mean confidence interval (`mu ± crit * se`), the prediction interval
propagates between-study heterogeneity (`sqrt(se^2 + tau2)`), capturing the plausible
range of true site-level effects (Higgins, Thompson & Spiegelhalter 2009; IntHout et al.
2016).

# Fields
- `estimate::Float64`: predictive mean (`mu`).
- `se_pred::Float64`: predictive standard deviation `sqrt(se^2 + tau2)`.
- `lower::Float64`, `upper::Float64`: lower and upper prediction interval bounds.
- `level::Float64`: nominal prediction coverage probability.
- `df::Float64`: degrees of freedom used (`k - 2` for `:hts`, `Inf` or `k - 1` for
  `:metafor`, `Inf` for `:normal`).
- `method::Symbol`: interval method (`:hts`, `:metafor`, or `:normal`).
"""
struct PredictionInterval
    estimate::Float64
    se_pred::Float64
    lower::Float64
    upper::Float64
    level::Float64
    df::Float64
    method::Symbol
end

function Base.show(io::IO, pi::PredictionInterval)
    pct = round(100.0 * pi.level; digits = 1)
    print(
        io, "PredictionInterval(", pct, "% [",
        round(pi.lower; sigdigits = 4), ", ", round(pi.upper; sigdigits = 4),
        "], est=", round(pi.estimate; sigdigits = 4),
        ", se_pred=", round(pi.se_pred; sigdigits = 4),
        ", method=:", pi.method, ")"
    )
    return nothing
end

"""
    prediction_interval(res::MetaAnalysisResult; level = 0.95, method = :hts) -> PredictionInterval

Compute the site-level prediction interval for a new study/site from `res`.

# Methods
- `method = :hts` (default; Higgins, Thompson & Spiegelhalter 2009): uses Student's `t`
  distribution with `k - 2` degrees of freedom (`mu ± t_{k-2, 1-α/2} * sqrt(se^2 + tau2)`
  when `k >= 3`, falling back to normal `z` for `k < 3`).
- `method = :metafor`: matches CRAN `metafor::predict.rma` (normal `z` when `res.hksj` is
  `false`, `t_{k-1}` when `res.hksj` is `true`).
- `method = :normal`: normal `z_{1-α/2} * sqrt(se^2 + tau2)`.
"""
function prediction_interval(
        res::MetaAnalysisResult;
        level::Real = 0.95,
        method::Symbol = :hts
    )::PredictionInterval
    lvl = _validate_level(level)
    method in (:hts, :metafor, :normal) ||
        throw(
        MetaAnalysisValidationError(
            "prediction_interval method must be :hts, :metafor, or :normal; got :$method"
        )
    )
    se_pred = sqrt(res.se^2 + res.tau2)
    alpha = 1.0 - lvl
    df = if method === :hts
        res.k >= 3 ? Float64(res.k - 2) : Inf
    elseif method === :metafor
        res.hksj ? Float64(res.k - 1) : Inf
    else
        Inf
    end
    crit = isfinite(df) ?
        Distributions.quantile(Distributions.TDist(df), 1.0 - 0.5 * alpha) :
        Distributions.quantile(Distributions.Normal(), 1.0 - 0.5 * alpha)
    return PredictionInterval(
        res.mu, se_pred, res.mu - crit * se_pred, res.mu + crit * se_pred, lvl, df, method
    )
end

"""
    LeaveOneOutResult

Leave-one-out sensitivity analysis produced by [`leave_one_out`](@ref), recording the
refitted meta-analysis after omitting each study `i = 1, …, k` in turn.

Implements the `Tables.jl` row and column interfaces.
"""
struct LeaveOneOutResult
    study_labels::Vector{String}
    mu::Vector{Float64}
    se::Vector{Float64}
    ci_lower::Vector{Float64}
    ci_upper::Vector{Float64}
    z_or_t::Vector{Float64}
    pval::Vector{Float64}
    Q::Vector{Float64}
    tau2::Vector{Float64}
    I2::Vector{Float64}
    H2::Vector{Float64}
end

Base.length(r::LeaveOneOutResult) = length(r.study_labels)
Base.isempty(r::LeaveOneOutResult) = isempty(r.study_labels)

function Base.show(io::IO, r::LeaveOneOutResult)
    print(
        io, "LeaveOneOutResult(k=", length(r.study_labels),
        ", mu_range=[", round(minimum(r.mu); sigdigits = 4), ", ",
        round(maximum(r.mu); sigdigits = 4), "])"
    )
    return nothing
end

const _L1O_COLS = (
    :omitted_study, :mu, :se, :ci_lower, :ci_upper,
    :z_or_t, :pval, :Q, :tau2, :I2, :H2,
)
const _L1O_TYPES = (
    String, Float64, Float64, Float64, Float64,
    Float64, Float64, Float64, Float64, Float64, Float64,
)

Tables.istable(::Type{LeaveOneOutResult}) = true
Tables.rowaccess(::Type{LeaveOneOutResult}) = true
Tables.columnaccess(::Type{LeaveOneOutResult}) = true
Tables.schema(::LeaveOneOutResult) = Tables.Schema(_L1O_COLS, _L1O_TYPES)

function Tables.columns(r::LeaveOneOutResult)
    return NamedTuple{_L1O_COLS}(
        (
            copy(r.study_labels), copy(r.mu), copy(r.se), copy(r.ci_lower), copy(r.ci_upper),
            copy(r.z_or_t), copy(r.pval), copy(r.Q), copy(r.tau2), copy(r.I2), copy(r.H2),
        )
    )
end

function Tables.rows(r::LeaveOneOutResult)
    k = length(r.study_labels)
    out = Vector{NamedTuple{_L1O_COLS, Tuple{_L1O_TYPES...}}}(undef, k)
    @inbounds for i in 1:k
        out[i] = NamedTuple{_L1O_COLS}(
            (
                r.study_labels[i], r.mu[i], r.se[i], r.ci_lower[i], r.ci_upper[i],
                r.z_or_t[i], r.pval[i], r.Q[i], r.tau2[i], r.I2[i], r.H2[i],
            )
        )
    end
    return out
end

"""
    leave_one_out(res::MetaAnalysisResult) -> LeaveOneOutResult

Re-fit `res` leaving each study out in turn (`k >= 3` required when `res.hksj` is `true`,
`k >= 2` otherwise), matching CRAN `metafor::leave1out`.
"""
function leave_one_out(res::MetaAnalysisResult)::LeaveOneOutResult
    k = res.k
    min_k = res.hksj ? 3 : 2
    k >= min_k ||
        throw(
        MetaAnalysisValidationError(
            "leave_one_out requires at least $min_k studies, got $k"
        )
    )
    mu = Vector{Float64}(undef, k)
    se = Vector{Float64}(undef, k)
    ci_l = Vector{Float64}(undef, k)
    ci_u = Vector{Float64}(undef, k)
    zt = Vector{Float64}(undef, k)
    pv = Vector{Float64}(undef, k)
    qv = Vector{Float64}(undef, k)
    t2 = Vector{Float64}(undef, k)
    i2 = Vector{Float64}(undef, k)
    h2 = Vector{Float64}(undef, k)
    y_sub = Vector{Float64}(undef, k - 1)
    v_sub = Vector{Float64}(undef, k - 1)

    for i in 1:k
        pos = 1
        @inbounds for j in 1:k
            j == i && continue
            y_sub[pos] = res.yi[j]
            v_sub[pos] = res.vi[j]
            pos += 1
        end
        sub = fit_meta_analysis(
            y_sub, v_sub;
            method = res.method, hksj = res.hksj, level = res.level, compute_tau2_ci = false
        )
        mu[i] = sub.mu
        se[i] = sub.se
        ci_l[i] = sub.ci_lower
        ci_u[i] = sub.ci_upper
        zt[i] = sub.z_or_t
        pv[i] = sub.pval
        qv[i] = sub.Q
        t2[i] = sub.tau2
        i2[i] = sub.I2
        h2[i] = sub.H2
    end

    return LeaveOneOutResult(
        copy(res.study_labels), mu, se, ci_l, ci_u, zt, pv, qv, t2, i2, h2
    )
end

"""
    InfluenceDiagnostics

Per-study outlier and influence diagnostics computed by [`influence_diagnostics`](@ref),
following Viechtbauer & Cheung (2010) and Baujat et al. (2002) (parity with CRAN
`metafor::influence` and `metafor::baujat`).

Implements the `Tables.jl` row and column interfaces.

# Fields
- `study_labels::Vector{String}`: study identifiers.
- `rstudent::Vector{Float64}`: externally studentized deleted residuals.
- `dffits::Vector{Float64}`: standardized change in fitted value upon omitting study `i`.
- `cook_d::Vector{Float64}`: Cook's distance `(mu - mu_{-i})^2 / se^2`.
- `hat::Vector{Float64}`: diagonal leverage (`raw_weights[i] / sum(raw_weights)`).
- `tau2_del::Vector{Float64}`: leave-one-out heterogeneity variance `tau2_{-i}`.
- `Q_del::Vector{Float64}`: leave-one-out heterogeneity statistic `Q_{-i}`.
- `baujat_x::Vector{Float64}`: contribution to overall heterogeneity `(yi - mu)^2 / (vi + tau2)`.
- `baujat_y::Vector{Float64}`: influence on pooled estimate `(mu - mu_{-i})^2 / se_{-i}^2`.
"""
struct InfluenceDiagnostics
    study_labels::Vector{String}
    rstudent::Vector{Float64}
    dffits::Vector{Float64}
    cook_d::Vector{Float64}
    hat::Vector{Float64}
    tau2_del::Vector{Float64}
    Q_del::Vector{Float64}
    baujat_x::Vector{Float64}
    baujat_y::Vector{Float64}
end

Base.length(d::InfluenceDiagnostics) = length(d.study_labels)
Base.isempty(d::InfluenceDiagnostics) = isempty(d.study_labels)

function Base.show(io::IO, d::InfluenceDiagnostics)
    imax = argmax(d.cook_d)
    print(
        io, "InfluenceDiagnostics(k=", length(d.study_labels),
        ", max_cook_d=", round(d.cook_d[imax]; sigdigits = 4),
        " at ", repr(d.study_labels[imax]), ")"
    )
    return nothing
end

const _INF_COLS = (
    :study, :rstudent, :dffits, :cook_d, :hat, :tau2_del, :Q_del, :baujat_x, :baujat_y,
)
const _INF_TYPES = (
    String, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64,
)

Tables.istable(::Type{InfluenceDiagnostics}) = true
Tables.rowaccess(::Type{InfluenceDiagnostics}) = true
Tables.columnaccess(::Type{InfluenceDiagnostics}) = true
Tables.schema(::InfluenceDiagnostics) = Tables.Schema(_INF_COLS, _INF_TYPES)

function Tables.columns(d::InfluenceDiagnostics)
    return NamedTuple{_INF_COLS}(
        (
            copy(d.study_labels), copy(d.rstudent), copy(d.dffits), copy(d.cook_d),
            copy(d.hat), copy(d.tau2_del), copy(d.Q_del), copy(d.baujat_x), copy(d.baujat_y),
        )
    )
end

function Tables.rows(d::InfluenceDiagnostics)
    k = length(d.study_labels)
    out = Vector{NamedTuple{_INF_COLS, Tuple{_INF_TYPES...}}}(undef, k)
    @inbounds for i in 1:k
        out[i] = NamedTuple{_INF_COLS}(
            (
                d.study_labels[i], d.rstudent[i], d.dffits[i], d.cook_d[i],
                d.hat[i], d.tau2_del[i], d.Q_del[i], d.baujat_x[i], d.baujat_y[i],
            )
        )
    end
    return out
end

"""
    influence_diagnostics(res::MetaAnalysisResult) -> InfluenceDiagnostics

Compute per-study externally studentized residuals (`rstudent`), `dffits`, Cook's distance
(`cook_d`), leverage (`hat`), deleted heterogeneity (`tau2_del`, `Q_del`), and Baujat
coordinates (`baujat_x`, `baujat_y`), matching Viechtbauer & Cheung (2010) and CRAN
`metafor::influence` / `metafor::baujat`.
"""
function influence_diagnostics(res::MetaAnalysisResult)::InfluenceDiagnostics
    l1o = leave_one_out(res)
    k = res.k
    rstudent = Vector{Float64}(undef, k)
    dffits = Vector{Float64}(undef, k)
    cook_d = Vector{Float64}(undef, k)
    hat = copy(res.weights)
    baujat_x = Vector{Float64}(undef, k)
    baujat_y = Vector{Float64}(undef, k)
    se2 = res.se^2

    @inbounds for i in 1:k
        diff_mu = res.mu - l1o.mu[i]
        v_pred_del = res.vi[i] + l1o.tau2[i] + l1o.se[i]^2
        rstudent[i] = (res.yi[i] - l1o.mu[i]) / sqrt(v_pred_del)
        denom_dffits = sqrt(hat[i] * (res.vi[i] + l1o.tau2[i]))
        dffits[i] = denom_dffits > 0.0 ? diff_mu / denom_dffits : 0.0
        cook_d[i] = se2 > 0.0 ? (diff_mu^2) / se2 : 0.0
        baujat_x[i] = (res.yi[i] - res.mu)^2 / (res.vi[i] + res.tau2)
        baujat_y[i] = l1o.se[i] > 0.0 ? (diff_mu^2) / (l1o.se[i]^2) : 0.0
    end

    return InfluenceDiagnostics(
        copy(res.study_labels), rstudent, dffits, cook_d, hat,
        l1o.tau2, l1o.Q, baujat_x, baujat_y
    )
end
