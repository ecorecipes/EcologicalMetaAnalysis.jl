# Cross-taxon proxy transfer bias models, publication bias diagnostics (Egger, Begg,
# Duval-Tweedie trim-and-fill, PET-PEESE, Vevea-Hedges step selection model, Rosenthal &
# Orwin fail-safe N), and meta-research replication triage (Ioannidis PPV, winner's curse
# shrinkage, and replication power).

# ==============================================================================
# 1. Cross-Taxon Proxy Transfer Bias Model
# ==============================================================================

"""
    ProxyTransferModel

Bias-expanded site/taxon predictive distribution converting a meta-analytic synthesis
([`MetaAnalysisResult`](@ref) or [`MultilevelMetaResult`](@ref)) from a source taxon or
system to a focal target taxon/system by adding directional shift bounds
`[shift_lower, shift_upper]` and inflating predictive variance by `variance_inflation`.

Designed to feed directly into [`to_literature_parameter`](@ref) (with grade
`:proxy_taxon`), `transfer_credal_set` (`DecisionAnalysis`), `predictive_sample_belief`,
and `to_mc_node` (`ExpertElicitation`).

# Fields
- `mu::Float64`: source meta-analytic grand mean.
- `se::Float64`: source meta-analytic grand-mean SE.
- `tau2::Float64`: source between-study (or total multilevel) heterogeneity variance.
- `shift_lower::Float64`, `shift_upper::Float64`: directional transfer-bias interval bounds.
- `variance_inflation::Float64`: multiplicative predictive-variance inflation factor (`> 0`).
- `source_taxon::String`, `target_taxon::String`: source and target taxon/system labels.
- `predictive_mean_lower::Float64`, `predictive_mean_upper::Float64`: shifted mean bounds
  `mu + shift_lower` and `mu + shift_upper`.
- `predictive_sd::Float64`: inflated site-level predictive SD
  `sqrt(variance_inflation * (se^2 + tau2))`.
- `interval_lower::Float64`, `interval_upper::Float64`: conservative predictive envelope
  `[predictive_mean_lower - crit * predictive_sd, predictive_mean_upper + crit * predictive_sd]`.
- `level::Float64`: nominal interval level.
- `k::Int`: number of primary studies in source meta-analysis.
- `notes::String`: optional transfer-bias rationale.
"""
struct ProxyTransferModel
    mu::Float64
    se::Float64
    tau2::Float64
    shift_lower::Float64
    shift_upper::Float64
    variance_inflation::Float64
    source_taxon::String
    target_taxon::String
    predictive_mean_lower::Float64
    predictive_mean_upper::Float64
    predictive_sd::Float64
    interval_lower::Float64
    interval_upper::Float64
    level::Float64
    k::Int
    notes::String
end

function Base.show(io::IO, p::ProxyTransferModel)
    src = isempty(p.source_taxon) ? "source" : p.source_taxon
    tgt = isempty(p.target_taxon) ? "target" : p.target_taxon
    print(
        io, "ProxyTransferModel(", src, " -> ", tgt,
        ", mean∈[", round(p.predictive_mean_lower; sigdigits = 4), ", ",
        round(p.predictive_mean_upper; sigdigits = 4), "]",
        ", pred_sd=", round(p.predictive_sd; sigdigits = 4),
        ", envelope=[", round(p.interval_lower; sigdigits = 4), ", ",
        round(p.interval_upper; sigdigits = 4), "])"
    )
    return nothing
end

"""
    apply_proxy_transfer(res::Union{MetaAnalysisResult, MultilevelMetaResult},
                         shift_lower::Real, shift_upper::Real;
                         variance_inflation = 1.0, source_taxon = "",
                         target_taxon = "", level = 0.95, method = :hts,
                         notes = "") -> ProxyTransferModel

Construct a bias-expanded [`ProxyTransferModel`](@ref) for transferring a meta-analytic
estimate from `source_taxon` to `target_taxon`.

- `shift_lower <= shift_upper`: plausible directional additive shift interval when
  transferring from the source taxon to the target taxon.
- `variance_inflation > 0` (typically `>= 1.0`): multiplicative factor inflating the
  site-level predictive variance `se^2 + tau2`.
"""
function apply_proxy_transfer(
        res::Union{MetaAnalysisResult, MultilevelMetaResult},
        shift_lower::Real,
        shift_upper::Real;
        variance_inflation::Real = 1.0,
        source_taxon::AbstractString = "",
        target_taxon::AbstractString = "",
        level::Real = 0.95,
        method::Symbol = :hts,
        notes::AbstractString = ""
    )::ProxyTransferModel
    sl = Float64(shift_lower)
    su = Float64(shift_upper)
    vi_fac = Float64(variance_inflation)
    lvl = _validate_level(level)
    (isfinite(sl) && isfinite(su) && sl <= su) ||
        throw(
        MetaAnalysisValidationError(
            "shift bounds must be finite and satisfy shift_lower ($sl) <= shift_upper ($su)"
        )
    )
    (isfinite(vi_fac) && vi_fac > 0.0) ||
        throw(
        MetaAnalysisValidationError(
            "variance_inflation must be positive and finite, got $variance_inflation"
        )
    )
    method in (:hts, :metafor, :normal) ||
        throw(
        MetaAnalysisValidationError(
            "method must be :hts, :metafor, or :normal; got :$method"
        )
    )
    tau2_eff = res isa MetaAnalysisResult ? res.tau2 : res.tau2_total
    pred_sd = sqrt(vi_fac * (res.se^2 + tau2_eff))
    alpha = 1.0 - lvl
    df = if method === :hts
        res.k >= 3 ? Float64(res.k - 2) : Inf
    elseif method === :metafor && res isa MetaAnalysisResult && res.hksj
        Float64(res.k - 1)
    else
        Inf
    end
    crit = isfinite(df) ?
        Distributions.quantile(Distributions.TDist(df), 1.0 - 0.5 * alpha) :
        Distributions.quantile(Distributions.Normal(), 1.0 - 0.5 * alpha)
    mean_lo = res.mu + sl
    mean_hi = res.mu + su
    env_lo = mean_lo - crit * pred_sd
    env_hi = mean_hi + crit * pred_sd

    return ProxyTransferModel(
        res.mu, res.se, tau2_eff, sl, su, vi_fac,
        String(source_taxon), String(target_taxon),
        mean_lo, mean_hi, pred_sd, env_lo, env_hi, lvl, res.k, String(notes)
    )
end

# ==============================================================================
# 2. Publication Bias: Egger, Begg Rank Test, Trim-and-Fill, PET-PEESE,
#    Vevea-Hedges Selection Model, and Fail-Safe N
# ==============================================================================

# Internal weighted linear regression y = b0 + b1 * x with weights w = 1 / vi and
# multiplicative residual dispersion (matching R lm(y ~ x, weights = 1 / vi)).
function _wls_simple(
        y::Vector{Float64}, x::Vector{Float64}, w::Vector{Float64}
    )
    k = length(y)
    k >= 3 ||
        throw(MetaAnalysisValidationError("weighted regression requires at least 3 studies, got $k"))
    sw = 0.0
    swx = 0.0
    swx2 = 0.0
    swy = 0.0
    swxy = 0.0
    @inbounds for i in 1:k
        wi = w[i]
        xi = x[i]
        yi = y[i]
        sw += wi
        swx += wi * xi
        swx2 += wi * xi * xi
        swy += wi * yi
        swxy += wi * xi * yi
    end
    det = sw * swx2 - swx^2
    det > 1.0e-15 * sw * swx2 ||
        throw(MetaAnalysisValidationError("predictor has zero variance; regression is singular"))
    b0 = (swx2 * swy - swx * swxy) / det
    b1 = (sw * swxy - swx * swy) / det
    rss = 0.0
    @inbounds for i in 1:k
        ri = y[i] - (b0 + b1 * x[i])
        rss += w[i] * ri * ri
    end
    df = k - 2
    sigma2 = rss / df
    se0 = sqrt(max(0.0, sigma2 * swx2 / det))
    se1 = sqrt(max(0.0, sigma2 * sw / det))
    t0 = se0 > 0.0 ? b0 / se0 : 0.0
    t1 = se1 > 0.0 ? b1 / se1 : 0.0
    td = Distributions.TDist(df)
    p0 = 2.0 * Distributions.ccdf(td, abs(t0))
    p1 = 2.0 * Distributions.ccdf(td, abs(t1))
    return (; b0, se0, t0, p0, b1, se1, t1, p1, df, sigma2)
end

"""
    EggerTestResult

Result of Egger's weighted linear regression funnel-plot asymmetry test
(Egger et al. 1997; CRAN `metafor::regtest(..., model = "lm")`), returned by
[`egger_test`](@ref).

# Fields
- `predictor::Symbol`: `:sei` (default) or `:vi`.
- `intercept::Float64`, `intercept_se::Float64`: estimated bias-adjusted limit effect and SE.
- `slope::Float64`, `slope_se::Float64`: asymmetry slope (equivalent to Egger's intercept
  in the standardized-normal-deviate regression) and SE.
- `tval::Float64`, `df::Int`, `pval::Float64`: asymmetry `t`-statistic (`slope / slope_se`),
  degrees of freedom (`k - 2`), and two-sided p-value.
"""
struct EggerTestResult
    predictor::Symbol
    intercept::Float64
    intercept_se::Float64
    slope::Float64
    slope_se::Float64
    tval::Float64
    df::Int
    pval::Float64
end

function Base.show(io::IO, r::EggerTestResult)
    print(
        io, "EggerTestResult(predictor=:", r.predictor,
        ", t=", round(r.tval; sigdigits = 4),
        ", df=", r.df,
        ", p=", round(r.pval; sigdigits = 4),
        ", limit_est=", round(r.intercept; sigdigits = 4), ")"
    )
    return nothing
end

"""
    egger_test(yi, vi; predictor = :sei) -> EggerTestResult
    egger_test(res::MetaAnalysisResult; predictor = :sei) -> EggerTestResult

Perform Egger's weighted regression test for funnel-plot asymmetry (Egger et al. 1997),
matching CRAN `metafor::regtest(..., model = "lm")`.

Fits `yi = b0 + b1 * x_i` with inverse-variance weights `1 / vi` and multiplicative
dispersion `sigma^2 = RSS / (k - 2)`, where `x_i = sqrt(vi)` (`predictor = :sei`,
default) or `x_i = vi` (`predictor = :vi`). The asymmetry test statistic is the `t`-test
for `b1 = 0` on `k - 2` degrees of freedom.
"""
function egger_test(
        yi::AbstractVector{<:Real},
        vi::AbstractVector{<:Real};
        predictor::Symbol = :sei
    )::EggerTestResult
    predictor in (:sei, :vi) ||
        throw(MetaAnalysisValidationError("predictor must be :sei or :vi, got :$predictor"))
    yv, vv = _validate_yi_vi(yi, vi; min_k = 3)
    x = predictor === :sei ? sqrt.(vv) : copy(vv)
    w = Float64[1.0 / v for v in vv]
    fit = _wls_simple(yv, x, w)
    return EggerTestResult(
        predictor, fit.b0, fit.se0, fit.b1, fit.se1, fit.t1, fit.df, fit.p1
    )
end

function egger_test(res::MetaAnalysisResult; predictor::Symbol = :sei)::EggerTestResult
    return egger_test(res.yi, res.vi; predictor)
end

"""
    BeggRankTestResult

Result of Begg & Mazumdar's (1994) rank correlation test for funnel-plot asymmetry
(matching CRAN `metafor::ranktest`), returned by [`begg_rank_test`](@ref).

# Fields
- `tau::Float64`: Kendall's `tau_b` rank correlation between standardized effects `yi*`
  and sampling variances `vi`.
- `zval::Float64`: continuity-corrected normal test statistic.
- `pval::Float64`: two-sided p-value.
- `S::Int`: Kendall score `concordant - discordant`.
- `k::Int`: number of studies.
"""
struct BeggRankTestResult
    tau::Float64
    zval::Float64
    pval::Float64
    S::Int
    k::Int
end

function Base.show(io::IO, r::BeggRankTestResult)
    print(
        io, "BeggRankTestResult(tau=", round(r.tau; sigdigits = 4),
        ", z=", round(r.zval; sigdigits = 4),
        ", p=", round(r.pval; sigdigits = 4), ", k=", r.k, ")"
    )
    return nothing
end

function _tie_groups(x::Vector{Float64})::Vector{Int}
    xs = sort(x)
    n = length(xs)
    groups = Int[]
    i = 1
    while i <= n
        j = i + 1
        while j <= n && xs[j] == xs[i]
            j += 1
        end
        cnt = j - i
        cnt > 1 && push!(groups, cnt)
        i = j
    end
    return groups
end

# Exact Kendall inversion distribution via Harding (1984) sliding-window recurrence,
# scaled by 1/m at each step to prevent overflow. Returns two-sided P(|S| >= |S_obs|).
function _kendall_exact_pval(k::Int, abs_S::Int)::Float64
    n_pairs = (k * (k - 1)) ÷ 2
    abs_S <= 0 && return 1.0
    q = (n_pairs - abs_S) ÷ 2
    q < 0 && return 0.0
    p = Float64[1.0]
    for m in 2:k
        prev_len = length(p)
        new_len = min(q + 1, prev_len + m - 1)
        p_new = Vector{Float64}(undef, new_len)
        acc = 0.0
        @inbounds for s in 0:(new_len - 1)
            if s < prev_len
                acc += p[s + 1]
            end
            if s >= m
                acc -= p[s - m + 1]
            end
            p_new[s + 1] = acc / m
        end
        p = p_new
    end
    tail = sum(p)
    return min(1.0, 2.0 * tail)
end

"""
    begg_rank_test(yi, vi) -> BeggRankTestResult
    begg_rank_test(res::MetaAnalysisResult) -> BeggRankTestResult

Perform Begg & Mazumdar's (1994) rank correlation test between standardized effect sizes
`y*_i = (yi - mu_FE) / sqrt(vi - v_FE)` and sampling variances `vi`, computing Kendall's
`tau_b` with exact permutation p-values when there are no ties (Harding 1984, matching CRAN
`metafor::ranktest` and `scipy.stats.kendalltau`) and tie-adjusted normal approximation
otherwise.
"""
function begg_rank_test(
        yi::AbstractVector{<:Real},
        vi::AbstractVector{<:Real}
    )::BeggRankTestResult
    yv, vv = _validate_yi_vi(yi, vi; min_k = 3)
    k = length(yv)
    st0 = _uni_stats(yv, vv, 0.0)
    mu_fe = st0.mu
    v_fe = 1.0 / st0.s1
    ystar = Vector{Float64}(undef, k)
    @inbounds for i in 1:k
        vstar = max(vv[i] - v_fe, 1.0e-15)
        ystar[i] = (yv[i] - mu_fe) / sqrt(vstar)
    end

    conc = 0
    disc = 0
    @inbounds for i in 1:(k - 1)
        yi_s = ystar[i]
        vi_s = vv[i]
        for j in (i + 1):k
            dy = ystar[j] - yi_s
            dv = vv[j] - vi_s
            prod = dy * dv
            if prod > 0.0
                conc += 1
            elseif prod < 0.0
                disc += 1
            end
        end
    end
    S = conc - disc
    n_pairs = (k * (k - 1)) ÷ 2
    ty = _tie_groups(ystar)
    tv = _tie_groups(vv)
    sum_ty = sum(t -> (t * (t - 1)) ÷ 2, ty; init = 0)
    sum_tv = sum(t -> (t * (t - 1)) ÷ 2, tv; init = 0)
    denom = sqrt(Float64(n_pairs - sum_ty) * Float64(n_pairs - sum_tv))
    tau = denom > 0.0 ? Float64(S) / denom : 0.0

    # Exact Kendall (1970) tie-adjusted variance of S
    kf = Float64(k)
    v0 = kf * (kf - 1.0) * (2.0 * kf + 5.0)
    vt = sum(t -> Float64(t) * (t - 1.0) * (2.0 * t + 5.0), ty; init = 0.0)
    vu = sum(t -> Float64(t) * (t - 1.0) * (2.0 * t + 5.0), tv; init = 0.0)
    s_ty2 = sum(t -> Float64(t) * (t - 1.0), ty; init = 0.0)
    s_tv2 = sum(t -> Float64(t) * (t - 1.0), tv; init = 0.0)
    s_ty3 = sum(t -> Float64(t) * (t - 1.0) * (t - 2.0), ty; init = 0.0)
    s_tv3 = sum(t -> Float64(t) * (t - 1.0) * (t - 2.0), tv; init = 0.0)
    v1 = (s_ty2 * s_tv2) / (2.0 * kf * (kf - 1.0))
    v2 = k >= 3 ? (s_ty3 * s_tv3) / (9.0 * kf * (kf - 1.0) * (kf - 2.0)) : 0.0
    var_s = (v0 - vt - vu) / 18.0 + v1 + v2

    zval = (S == 0 || var_s <= 0.0) ? 0.0 : Float64(S) / sqrt(var_s)
    pval = if isempty(ty) && isempty(tv) && k <= 300
        _kendall_exact_pval(k, abs(S))
    else
        2.0 * Distributions.ccdf(Distributions.Normal(), abs(zval))
    end
    return BeggRankTestResult(tau, zval, pval, S, k)
end

function begg_rank_test(res::MetaAnalysisResult)::BeggRankTestResult
    return begg_rank_test(res.yi, res.vi)
end

"""
    TrimAndFillResult

Result of Duval & Tweedie's (2000) trim-and-fill publication-bias sensitivity analysis
(matching CRAN `metafor::trimfill`), returned by [`trim_and_fill`](@ref).

# Fields
- `estimator::Symbol`: `:L0` or `:R0`.
- `side::Symbol`: side on which missing studies are imputed (`:left` or `:right`).
- `k0::Int`: estimated number of missing studies.
- `se_k0::Float64`: approximate SE of `k0` (for `:L0`).
- `original::MetaAnalysisResult`: original meta-analysis result.
- `adjusted::MetaAnalysisResult`: refitted meta-analysis on observed + imputed studies.
- `imputed_yi::Vector{Float64}`, `imputed_vi::Vector{Float64}`: imputed effect sizes and
  sampling variances.
- `converged::Bool`, `iterations::Int`: loop convergence status and iteration count.
"""
struct TrimAndFillResult
    estimator::Symbol
    side::Symbol
    k0::Int
    se_k0::Float64
    original::MetaAnalysisResult
    adjusted::MetaAnalysisResult
    imputed_yi::Vector{Float64}
    imputed_vi::Vector{Float64}
    converged::Bool
    iterations::Int
end

function Base.show(io::IO, r::TrimAndFillResult)
    print(
        io, "TrimAndFillResult(:", r.estimator, ", side=:", r.side,
        ", k0=", r.k0,
        ", orig_mu=", round(r.original.mu; sigdigits = 4),
        ", adj_mu=", round(r.adjusted.mu; sigdigits = 4),
        " ± ", round(r.adjusted.se; sigdigits = 4), ")"
    )
    return nothing
end

# Average ranks (1-based) matching R rank(x, ties.method = "average").
function _average_ranks(x::Vector{Float64})::Vector{Float64}
    n = length(x)
    p = sortperm(x)
    ranks = Vector{Float64}(undef, n)
    i = 1
    while i <= n
        j = i
        while j < n && x[p[j + 1]] == x[p[i]]
            j += 1
        end
        avg = 0.5 * (i + j)
        for t in i:j
            ranks[p[t]] = avg
        end
        i = j + 1
    end
    return ranks
end

"""
    trim_and_fill(res::MetaAnalysisResult; estimator = :L0, side = :auto,
                  ma_method = res.method, maxiter = 100) -> TrimAndFillResult

Perform Duval & Tweedie's (2000) trim-and-fill sensitivity analysis using either the `:L0`
(default) or `:R0` rank-based missing-study estimator (matching CRAN `metafor::trimfill`).

- `side = :auto` (default) determines whether missing studies lie on the `:left` or `:right`
  side of the funnel plot via the sign of Egger's weighted regression slope (`slope > 0`
  indicates missing studies on the `:left`, `slope <= 0` on the `:right`).
- `ma_method = res.method` (default, matching `metafor::trimfill`) specifies the estimator
  used to update the funnel center during trimming iterations (pass `ma_method = :FE` for
  fixed-effect centering as in Duval & Tweedie's original FE variant); the final augmented
  dataset is refitted using `res.method` (and `res.hksj`).
"""
function trim_and_fill(
        res::MetaAnalysisResult;
        estimator::Symbol = :L0,
        side::Symbol = :auto,
        ma_method::Symbol = res.method,
        maxiter::Integer = 100
    )::TrimAndFillResult
    estimator in (:L0, :R0) ||
        throw(MetaAnalysisValidationError("estimator must be :L0 or :R0, got :$estimator"))
    side in (:auto, :left, :right) ||
        throw(MetaAnalysisValidationError("side must be :auto, :left, or :right, got :$side"))
    ma_method in VALID_META_METHODS ||
        throw(MetaAnalysisValidationError("invalid ma_method :$ma_method"))
    res.k >= 3 ||
        throw(MetaAnalysisValidationError("trim_and_fill requires at least 3 studies, got $(res.k)"))
    maxit = Int(maxiter)
    maxit >= 1 || throw(MetaAnalysisValidationError("maxiter must be >= 1"))

    k = res.k
    resolved_side = if side === :auto
        eg = try
            egger_test(res.yi, res.vi; predictor = :sei)
        catch
            nothing
        end
        (eg === nothing || eg.slope >= 0.0) ? :left : :right
    else
        side
    end

    # Flip sign when missing studies are on the right so missing side is always left
    flip = resolved_side === :right ? -1.0 : 1.0
    ord = sortperm(flip .* res.yi)
    y_sorted = Float64[flip * res.yi[i] for i in ord]
    v_sorted = Float64[res.vi[i] for i in ord]

    k0 = 0
    k0_prev = -1
    theta_hat = 0.0
    iter = 0
    converged = false

    while iter < maxit
        iter += 1
        k_trim = k - k0
        if k_trim < 1
            k0 = k - 1
            k_trim = 1
        end
        # Trim the k0 rightmost (largest) studies
        y_trim = y_sorted[1:k_trim]
        v_trim = v_sorted[1:k_trim]
        theta_hat = fit_meta_analysis(
            y_trim, v_trim; method = ma_method, compute_tau2_ci = false
        ).mu

        dev = Float64[y_sorted[i] - theta_hat for i in 1:k]
        abs_dev = abs.(dev)
        ranks = _average_ranks(abs_dev)
        signed_ranks = Float64[dev[i] > 0.0 ? ranks[i] : (dev[i] < 0.0 ? -ranks[i] : 0.0) for i in 1:k]

        k0_new = if estimator === :L0
            tn = 0.0
            @inbounds for i in 1:k
                signed_ranks[i] > 0.0 && (tn += ranks[i])
            end
            est = (4.0 * tn - Float64(k) * (k + 1.0)) / (2.0 * k - 1.0)
            clamp(round(Int, est), 0, k - 1)
        else # :R0
            max_neg = 0.0
            @inbounds for i in 1:k
                if signed_ranks[i] < 0.0 && ranks[i] > max_neg
                    max_neg = ranks[i]
                end
            end
            gamma = 0
            @inbounds for i in 1:k
                if signed_ranks[i] > 0.0 && ranks[i] > max_neg
                    gamma += 1
                end
            end
            clamp(gamma - 1, 0, k - 1)
        end

        if k0_new == k0
            converged = true
            break
        end
        if k0_new == k0_prev
            # 2-cycle oscillation safeguard: take conservative smaller k0
            k0 = min(k0, k0_new)
            converged = true
            break
        end
        k0_prev = k0
        k0 = k0_new
    end

    # Compute final theta_hat at converged k0
    k_trim = max(1, k - k0)
    theta_hat = fit_meta_analysis(
        y_sorted[1:k_trim], v_sorted[1:k_trim]; method = ma_method, compute_tau2_ci = false
    ).mu

    # Mirror the k0 rightmost studies around theta_hat
    imp_y = Vector{Float64}(undef, k0)
    imp_v = Vector{Float64}(undef, k0)
    for j in 1:k0
        src_idx = k - k0 + j
        imp_y[j] = flip * (2.0 * theta_hat - y_sorted[src_idx])
        imp_v[j] = v_sorted[src_idx]
    end

    if k0 == 0
        adjusted = res
    else
        all_y = vcat(res.yi, imp_y)
        all_v = vcat(res.vi, imp_v)
        all_labels = vcat(res.study_labels, String["imputed_$j" for j in 1:k0])
        adjusted = fit_meta_analysis(
            all_y, all_v;
            method = res.method, hksj = res.hksj, level = res.level,
            study_labels = all_labels
        )
    end

    # Approximate SE of k0 (Duval & Tweedie 2000)
    se_k0 = if estimator === :L0
        var_tn = (Float64(k) * (k + 1.0) * (2.0 * k + 1.0)) / 24.0
        4.0 * sqrt(var_tn) / (2.0 * k - 1.0)
    else
        sqrt(2.0 * Float64(k0 + 1))
    end

    return TrimAndFillResult(
        estimator, resolved_side, k0, se_k0, res, adjusted, imp_y, imp_v, converged, iter
    )
end

"""
    PetPeeseResult

Result of Stanley & Doucouliagos's (2014) conditional PET-PEESE precision-effect regression
for publication-bias adjustment, returned by [`pet_peese`](@ref).

# Fields
- `pet_estimate::Float64`, `pet_se::Float64`, `pet_pval::Float64`, `pet_slope::Float64`:
  PET (`yi ~ sei`, weights `1 / vi`) intercept estimate, SE, two-sided p-value, and slope.
- `peese_estimate::Float64`, `peese_se::Float64`, `peese_pval::Float64`,
  `peese_slope::Float64`: PEESE (`yi ~ vi`, weights `1 / vi`) intercept estimate, SE,
  two-sided p-value, and slope.
- `selected::Symbol`: conditionally selected estimator (`:PEESE` if PET intercept passes
  significance rule, otherwise `:PET`).
- `estimate::Float64`, `se::Float64`, `ci_lower::Float64`, `ci_upper::Float64`,
  `pval::Float64`: summary of the conditionally selected estimator.
- `df::Int`, `alpha::Float64`, `level::Float64`.
"""
struct PetPeeseResult
    pet_estimate::Float64
    pet_se::Float64
    pet_pval::Float64
    pet_slope::Float64
    peese_estimate::Float64
    peese_se::Float64
    peese_pval::Float64
    peese_slope::Float64
    selected::Symbol
    estimate::Float64
    se::Float64
    ci_lower::Float64
    ci_upper::Float64
    pval::Float64
    df::Int
    alpha::Float64
    level::Float64
end

function Base.show(io::IO, r::PetPeeseResult)
    print(
        io, "PetPeeseResult(selected=:", r.selected,
        ", est=", round(r.estimate; sigdigits = 4), " ± ", round(r.se; sigdigits = 4),
        ", PET=", round(r.pet_estimate; sigdigits = 4),
        ", PEESE=", round(r.peese_estimate; sigdigits = 4), ")"
    )
    return nothing
end

"""
    pet_peese(yi, vi; alpha = 0.10, level = 0.95) -> PetPeeseResult
    pet_peese(res::MetaAnalysisResult; alpha = 0.10, level = 0.95) -> PetPeeseResult

Compute conditional PET-PEESE publication-bias adjusted estimates (Stanley & Doucouliagos
2014). Uses PEESE (`yi ~ vi`, weighted by `1 / vi`) if the PET intercept (`yi ~ sqrt(vi)`)
is statistically significant at two-sided level `alpha` (default `0.10`, equivalent to
one-sided `0.05` in the direction of the effect), and retains PET otherwise.
"""
function pet_peese(
        yi::AbstractVector{<:Real},
        vi::AbstractVector{<:Real};
        alpha::Real = 0.1,
        level::Real = 0.95
    )::PetPeeseResult
    af = Float64(alpha)
    (isfinite(af) && 0.0 < af < 1.0) ||
        throw(MetaAnalysisValidationError("alpha must lie in (0, 1), got $alpha"))
    lvl = _validate_level(level)
    yv, vv = _validate_yi_vi(yi, vi; min_k = 3)
    w = Float64[1.0 / v for v in vv]
    pet = _wls_simple(yv, sqrt.(vv), w)
    peese = _wls_simple(yv, vv, w)

    selected = pet.p0 < af ? :PEESE : :PET
    est = selected === :PEESE ? peese.b0 : pet.b0
    se = selected === :PEESE ? peese.se0 : pet.se0
    pv = selected === :PEESE ? peese.p0 : pet.p0
    crit = Distributions.quantile(Distributions.TDist(pet.df), 1.0 - 0.5 * (1.0 - lvl))
    return PetPeeseResult(
        pet.b0, pet.se0, pet.p0, pet.b1,
        peese.b0, peese.se0, peese.p0, peese.b1,
        selected, est, se, est - crit * se, est + crit * se, pv,
        pet.df, af, lvl
    )
end

function pet_peese(res::MetaAnalysisResult; alpha::Real = 0.1, level::Real = 0.95)::PetPeeseResult
    return pet_peese(res.yi, res.vi; alpha, level)
end

# Vevea & Hedges (1995) step weight-function selection model log-likelihood.
function _selmodel_loglik(
        mu::Float64,
        tau2::Float64,
        weights_free::AbstractVector{Float64},
        yi::Vector{Float64},
        vi::Vector{Float64},
        sei::Vector{Float64},
        z_cuts::Vector{Float64},
        bin_idx::Vector{Int},
        sign_alt::Float64
    )::Float64
    tau2 < 0.0 && return -Inf
    n_bins = length(weights_free) + 1
    @inbounds for j in 1:(n_bins - 1)
        (isfinite(weights_free[j]) && weights_free[j] > 0.0) || return -Inf
    end
    norm_d = Distributions.Normal()
    ll = 0.0
    k = length(yi)
    @inbounds for i in 1:k
        si = sqrt(vi[i] + tau2)
        bi = bin_idx[i]
        wi_obs = bi == 1 ? 1.0 : weights_free[bi - 1]
        z_y = (yi[i] - mu) / si
        log_f = -0.5 * log(2.0 * pi) - log(si) - 0.5 * z_y * z_y

        # Denominator sum_j omega_j * P(Y_i in bin j | mu, tau2)
        # For :greater (sign_alt = 1): p_i = 1 - Phi(y_i / sei_i), bin j is
        #   a_{j-1} < p <= a_j  <=>  sei_i * z_{1-a_j} <= y < sei_i * z_{1-a_{j-1}}.
        # For :less (sign_alt = -1): apply symmetrically to -y_i, -mu.
        mu_s = sign_alt * mu
        denom = 0.0
        for j in 1:n_bins
            wj = j == 1 ? 1.0 : weights_free[j - 1]
            hi_cut = z_cuts[j]      # z_{1 - a_{j-1}} (+Inf for j=1)
            lo_cut = z_cuts[j + 1]  # z_{1 - a_j}     (-Inf for j=n_bins)
            c_hi = isinf(hi_cut) ? 1.0 : Distributions.cdf(norm_d, (sei[i] * hi_cut - mu_s) / si)
            c_lo = isinf(lo_cut) ? 0.0 : Distributions.cdf(norm_d, (sei[i] * lo_cut - mu_s) / si)
            p_bin = max(0.0, c_hi - c_lo)
            denom += wj * p_bin
        end
        denom > 1.0e-300 || return -Inf
        ll += log(wi_obs) + log_f - log(denom)
    end
    return ll
end

function _numerical_hessian(f::F, x::Vector{Float64})::Matrix{Float64} where {F}
    n = length(x)
    H = zeros(Float64, n, n)
    h = Float64[max(1.0e-5, 1.0e-4 * abs(xi)) for xi in x]
    f0 = f(x)
    for i in 1:n
        xp = copy(x)
        xm = copy(x)
        xp[i] += h[i]
        xm[i] -= h[i]
        H[i, i] = (f(xp) - 2.0 * f0 + f(xm)) / (h[i]^2)
        for j in (i + 1):n
            xpp = copy(x); xpp[i] += h[i]; xpp[j] += h[j]
            xpm = copy(x); xpm[i] += h[i]; xpm[j] -= h[j]
            xmp = copy(x); xmp[i] -= h[i]; xmp[j] += h[j]
            xmm = copy(x); xmm[i] -= h[i]; xmm[j] -= h[j]
            hij = (f(xpp) - f(xpm) - f(xmp) + f(xmm)) / (4.0 * h[i] * h[j])
            H[i, j] = hij
            H[j, i] = hij
        end
    end
    return H
end

"""
    SelectionModelResult

Result of a Vevea & Hedges (1995) step weight-function random-effects selection model
fitted by [`selection_model`](@ref) (parity with CRAN `weightr::weightfunct` and
`metafor::selmodel(..., type = "stepfun")`).

# Fields
- `steps::Vector{Float64}`: interior one-sided p-value cutpoints (e.g. `[0.025]`).
- `alternative::Symbol`: selection direction (`:greater` or `:less`).
- `level::Float64`, `k::Int`.
- `mu::Float64`, `se::Float64`, `ci_lower::Float64`, `ci_upper::Float64`, `pval::Float64`:
  selection-adjusted pooled effect estimate and Wald inference.
- `tau2::Float64`, `tau::Float64`: selection-adjusted heterogeneity variance and SD.
- `weights::Vector{Float64}`: relative publication probability weights per p-value interval
  with `weights[1] == 1.0` fixed as reference.
- `bin_counts::Vector{Int}`: observed number of studies falling in each p-value interval.
- `unadjusted_mu::Float64`, `unadjusted_tau2::Float64`: ML estimates without selection
  (`weights == ones`).
- `loglik_adjusted::Float64`, `loglik_unadjusted::Float64`: adjusted and unadjusted
  log-likelihoods.
- `lrt_stat::Float64`, `lrt_df::Int`, `lrt_pval::Float64`: likelihood-ratio test of
  publication selection (`H0: omega_2 = ... = omega_m = 1`).
"""
struct SelectionModelResult
    steps::Vector{Float64}
    alternative::Symbol
    level::Float64
    k::Int
    mu::Float64
    se::Float64
    ci_lower::Float64
    ci_upper::Float64
    pval::Float64
    tau2::Float64
    tau::Float64
    weights::Vector{Float64}
    bin_counts::Vector{Int}
    unadjusted_mu::Float64
    unadjusted_tau2::Float64
    loglik_adjusted::Float64
    loglik_unadjusted::Float64
    lrt_stat::Float64
    lrt_df::Int
    lrt_pval::Float64
end

function Base.show(io::IO, r::SelectionModelResult)
    print(
        io, "SelectionModelResult(steps=", r.steps,
        ", mu=", round(r.mu; sigdigits = 4), " ± ", round(r.se; sigdigits = 4),
        ", tau2=", round(r.tau2; sigdigits = 4),
        ", weights=", round.(r.weights; sigdigits = 3),
        ", LRT_p=", round(r.lrt_pval; sigdigits = 3), ")"
    )
    return nothing
end

"""
    selection_model(yi, vi; steps = [0.025], alternative = :greater,
                    level = 0.95) -> SelectionModelResult
    selection_model(res::MetaAnalysisResult; steps = [0.025],
                    alternative = :greater, level = res.level) -> SelectionModelResult

Fit the Vevea & Hedges (1995) step weight-function random-effects selection model by
maximum likelihood, matching CRAN `metafor::selmodel(..., type = "stepfun")` and
`weightr::weightfunct`.

One-sided p-value intervals are formed from `[0; sort(steps); 1]`, with the most
significant bin (`[0, steps[1]]`) fixed at reference weight `1.0` and relative selection
weights `omega_2, …, omega_m > 0` estimated freely alongside `mu` and `tau2 >= 0`.
"""
function selection_model(
        yi::AbstractVector{<:Real},
        vi::AbstractVector{<:Real};
        steps::AbstractVector{<:Real} = Float64[0.025],
        alternative::Symbol = :greater,
        level::Real = 0.95
    )::SelectionModelResult
    alternative in (:greater, :less) ||
        throw(
        MetaAnalysisValidationError(
            "alternative must be :greater or :less, got :$alternative"
        )
    )
    lvl = _validate_level(level)
    yv, vv = _validate_yi_vi(yi, vi; min_k = 3)
    k = length(yv)
    sei = sqrt.(vv)

    st_vec = sort!(unique(Float64[Float64(s) for s in steps]))
    isempty(st_vec) &&
        throw(MetaAnalysisValidationError("steps must contain at least one cutpoint in (0, 1)"))
    all(s -> isfinite(s) && 0.0 < s < 1.0, st_vec) ||
        throw(MetaAnalysisValidationError("all steps must lie strictly in (0, 1), got $steps"))

    n_free = length(st_vec)
    n_bins = n_free + 1
    norm_d = Distributions.Normal()
    # z_cuts[1] = +Inf, z_cuts[j+1] = Phi^{-1}(1 - steps[j]), z_cuts[end] = -Inf
    z_cuts = Vector{Float64}(undef, n_bins + 1)
    z_cuts[1] = Inf
    for j in 1:n_free
        z_cuts[j + 1] = Distributions.quantile(norm_d, 1.0 - st_vec[j])
    end
    z_cuts[end] = -Inf

    sign_alt = alternative === :greater ? 1.0 : -1.0
    bin_idx = Vector{Int}(undef, k)
    bin_counts = zeros(Int, n_bins)
    @inbounds for i in 1:k
        pi_one = Distributions.ccdf(norm_d, sign_alt * yv[i] / sei[i])
        bi = n_bins
        for j in 1:n_free
            if pi_one <= st_vec[j]
                bi = j
                break
            end
        end
        bin_idx[i] = bi
        bin_counts[bi] += 1
    end

    # Unadjusted ML fit (omega = 1)
    ml_unadj = fit_meta_analysis(yv, vv; method = :ML, compute_tau2_ci = false)
    ll_unadj = _selmodel_loglik(
        ml_unadj.mu, ml_unadj.tau2, ones(Float64, n_free), yv, vv, sei, z_cuts, bin_idx, sign_alt
    )

    # Optimize [mu, tau2, log(w_2), ..., log(w_m)] with box constraints on tau2 >= 0
    # Using log-weights guarantees strictly positive weights and smooth curvature.
    function neg_ll_free(u::Vector{Float64})::Float64
        mu_v = u[1]
        t2_v = u[2]
        t2_v < 0.0 && return 1.0e30
        wf = Float64[exp(clamp(u[2 + j], -15.0, 15.0)) for j in 1:n_free]
        val = _selmodel_loglik(mu_v, t2_v, wf, yv, vv, sei, z_cuts, bin_idx, sign_alt)
        return isfinite(val) ? -val : 1.0e30
    end

    upper_t2 = max(100.0, 100.0 * max(ml_unadj.tau2, Statistics.var(yv)))
    lo = vcat(Float64[-1.0e4, 0.0], fill(-12.0, n_free))
    hi = vcat(Float64[1.0e4, upper_t2], fill(12.0, n_free))

    starts = Vector{Vector{Float64}}()
    push!(starts, vcat(Float64[ml_unadj.mu, max(ml_unadj.tau2, 1.0e-4)], zeros(Float64, n_free)))
    push!(starts, vcat(Float64[ml_unadj.mu, max(ml_unadj.tau2, 1.0e-4)], fill(-0.7, n_free)))
    push!(starts, vcat(Float64[0.5 * ml_unadj.mu, max(ml_unadj.tau2, 1.0e-3)], fill(-1.2, n_free)))

    best_u = copy(starts[1])
    best_ll = -neg_ll_free(best_u)
    opts = Optim.Options(; f_reltol = 1.0e-13, g_abstol = 1.0e-10, iterations = 600)

    for s0 in starts
        sc = clamp.(s0, lo .+ 1.0e-7, hi .- 1.0e-7)
        res_opt = try
            Optim.optimize(neg_ll_free, lo, hi, sc, Optim.Fminbox(Optim.BFGS()), opts)
        catch
            nothing
        end
        if res_opt !== nothing
            u_c = Optim.minimizer(res_opt)
            ll_c = -neg_ll_free(u_c)
            if ll_c > best_ll
                best_ll = ll_c
                best_u = u_c
            end
        end
    end

    # Also check exact boundary tau2 == 0
    function neg_ll_zero_tau(u0::Vector{Float64})::Float64
        wf = Float64[exp(clamp(u0[1 + j], -15.0, 15.0)) for j in 1:n_free]
        val = _selmodel_loglik(u0[1], 0.0, wf, yv, vv, sei, z_cuts, bin_idx, sign_alt)
        return isfinite(val) ? -val : 1.0e30
    end
    u0_start = vcat(Float64[best_u[1]], best_u[3:end])
    res_z = try
        Optim.optimize(neg_ll_zero_tau, u0_start, Optim.BFGS(), opts)
    catch
        nothing
    end
    if res_z !== nothing
        uz = Optim.minimizer(res_z)
        ll_z = -neg_ll_zero_tau(uz)
        if ll_z >= best_ll - 1.0e-12
            best_ll = ll_z
            best_u = vcat(Float64[uz[1], 0.0], uz[2:end])
        end
    end

    # Polish interior optimum with Nelder-Mead if tau2 > 0
    if best_u[2] > 1.0e-10
        res_nm = try
            Optim.optimize(
                neg_ll_free, best_u, Optim.NelderMead(),
                Optim.Options(; f_reltol = 1.0e-13, x_abstol = 1.0e-10, iterations = 1500)
            )
        catch
            nothing
        end
        if res_nm !== nothing
            unm = Optim.minimizer(res_nm)
            if unm[2] >= 0.0
                ll_nm = -neg_ll_free(unm)
                if ll_nm > best_ll
                    best_ll = ll_nm
                    best_u = unm
                end
            end
        end
    end

    mu_hat = best_u[1]
    tau2_hat = max(0.0, best_u[2])
    w_free = Float64[exp(best_u[2 + j]) for j in 1:n_free]
    w_all = vcat(Float64[1.0], w_free)

    # Observed Fisher information via numerical Hessian for SE(mu)
    se_mu = if tau2_hat > 1.0e-8
        H = _numerical_hessian(neg_ll_free, best_u)
        H_sym = 0.5 .* (H .+ H')
        F_h = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(H_sym); check = false)
        if LinearAlgebra.issuccess(F_h)
            cov_u = inv(F_h)
            sqrt(max(0.0, cov_u[1, 1]))
        else
            ml_unadj.se
        end
    else
        u0_hat = vcat(Float64[mu_hat], best_u[3:end])
        H = _numerical_hessian(neg_ll_zero_tau, u0_hat)
        H_sym = 0.5 .* (H .+ H')
        F_h = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(H_sym); check = false)
        if LinearAlgebra.issuccess(F_h)
            cov_u = inv(F_h)
            sqrt(max(0.0, cov_u[1, 1]))
        else
            ml_unadj.se
        end
    end

    crit = Distributions.quantile(norm_d, 1.0 - 0.5 * (1.0 - lvl))
    ci_l = mu_hat - crit * se_mu
    ci_u = mu_hat + crit * se_mu
    z_mu = se_mu > 0.0 ? mu_hat / se_mu : 0.0
    pval_mu = 2.0 * Distributions.ccdf(norm_d, abs(z_mu))

    lrt_stat = max(0.0, 2.0 * (best_ll - ll_unadj))
    lrt_pval = Distributions.ccdf(Distributions.Chisq(n_free), lrt_stat)

    return SelectionModelResult(
        st_vec, alternative, lvl, k,
        mu_hat, se_mu, ci_l, ci_u, pval_mu,
        tau2_hat, sqrt(tau2_hat), w_all, bin_counts,
        ml_unadj.mu, ml_unadj.tau2, best_ll, ll_unadj,
        lrt_stat, n_free, lrt_pval
    )
end

function selection_model(
        res::MetaAnalysisResult;
        steps::AbstractVector{<:Real} = Float64[0.025],
        alternative::Symbol = :greater,
        level::Real = res.level
    )::SelectionModelResult
    return selection_model(res.yi, res.vi; steps, alternative, level)
end

"""
    FailsafeNResult

Result of Rosenthal's (1979) or Orwin's (1983) fail-safe `N` calculation (matching CRAN
`metafor::fsn`), returned by [`failsafe_n`](@ref).

# Fields
- `method::Symbol`: `:rosenthal` or `:orwin`.
- `failsafe_n::Int`: minimum number of null (or zero-effect) unpublished studies needed to
  reduce significance (`:rosenthal`) or mean effect (`:orwin`) to the target threshold.
- `alpha::Float64`: target one-sided significance threshold (for `:rosenthal`).
- `target::Union{Nothing, Float64}`: target effect size (for `:orwin`).
- `observed_mean::Float64`: observed pooled/mean effect size.
- `k::Int`: number of observed studies.
"""
struct FailsafeNResult
    method::Symbol
    failsafe_n::Int
    alpha::Float64
    target::Union{Nothing, Float64}
    observed_mean::Float64
    k::Int
end

function Base.show(io::IO, r::FailsafeNResult)
    print(
        io, "FailsafeNResult(:", r.method, ", failsafe_n=", r.failsafe_n,
        ", k=", r.k, ")"
    )
    return nothing
end

"""
    failsafe_n(yi, vi; method = :rosenthal, alpha = 0.05, target = nothing,
               weighted = true) -> FailsafeNResult
    failsafe_n(res::MetaAnalysisResult; kwargs...) -> FailsafeNResult

Compute Rosenthal's (1979) or Orwin's (1983) fail-safe `N`, matching CRAN `metafor::fsn`.

- `method = :rosenthal`: `max(0, ceil(Int, (sum(yi ./ sqrt.(vi)))^2 / z_{1-alpha}^2 - k))`.
- `method = :orwin`: `max(0, ceil(Int, k * (mean_es - target) / target))`, using the
  inverse-variance weighted mean when `weighted = true` (matching `metafor::fsn`) or the
  unweighted mean when `weighted = false`. When `target === nothing`, defaults to
  `mean_es / 2`.
"""
function failsafe_n(
        yi::AbstractVector{<:Real},
        vi::AbstractVector{<:Real};
        method::Symbol = :rosenthal,
        alpha::Real = 0.05,
        target::Union{Nothing, Real} = nothing,
        weighted::Bool = true
    )::FailsafeNResult
    method in (:rosenthal, :orwin) ||
        throw(MetaAnalysisValidationError("failsafe_n method must be :rosenthal or :orwin, got :$method"))
    af = Float64(alpha)
    (isfinite(af) && 0.0 < af < 1.0) ||
        throw(MetaAnalysisValidationError("alpha must lie in (0, 1), got $alpha"))
    yv, vv = _validate_yi_vi(yi, vi; min_k = 1)
    k = length(yv)
    obs_mean = weighted ? _uni_stats(yv, vv, 0.0).mu : Statistics.mean(yv)

    if method === :rosenthal
        z_sum = sum(yv[i] / sqrt(vv[i]) for i in 1:k)
        z_crit = Distributions.quantile(Distributions.Normal(), 1.0 - af)
        raw = (z_sum^2) / (z_crit^2) - Float64(k)
        nfs = raw <= 0.0 ? 0 : ceil(Int, raw)
        return FailsafeNResult(:rosenthal, nfs, af, nothing, obs_mean, k)
    else
        tgt = target === nothing ? 0.5 * obs_mean : Float64(target)
        (isfinite(tgt) && tgt != 0.0) ||
            throw(MetaAnalysisValidationError("Orwin target must be finite and non-zero, got $tgt"))
        nfs = if sign(obs_mean) != sign(tgt) || abs(obs_mean) <= abs(tgt)
            0
        else
            ceil(Int, Float64(k) * (obs_mean - tgt) / tgt)
        end
        return FailsafeNResult(:orwin, max(0, nfs), af, tgt, obs_mean, k)
    end
end

function failsafe_n(res::MetaAnalysisResult; kwargs...)::FailsafeNResult
    return failsafe_n(res.yi, res.vi; kwargs...)
end

# ==============================================================================
# 3. Meta-Research & Replication Triage (Ioannidis PPV, Winner's Curse, Power)
# ==============================================================================

"""
    ioannidis_ppv(pre_study_odds, power, alpha = 0.05, bias_u = 0.0) -> Float64

Compute the Positive Predictive Value (PPV) of a statistically significant research claim
using Ioannidis's (2005, *PLoS Medicine* 2:e124) exact formula:

```math
\\mathrm{PPV} = \\frac{(1 - \\beta) R + u \\beta R}{R + \\alpha - \\beta R + u - u\\alpha + u\\beta R}
```

where `R = pre_study_odds > 0`, `1 - beta = power ∈ [0, 1]`, `alpha ∈ (0, 1)` is the
significance level, and `u = bias_u ∈ [0, 1]` is the proportion of probed analyses that
would not have been research findings but are nevertheless presented as positive due to
researcher bias or analytical flexibility.
"""
function ioannidis_ppv(
        pre_study_odds::Real,
        power::Real,
        alpha::Real = 0.05,
        bias_u::Real = 0.0
    )::Float64
    R = Float64(pre_study_odds)
    pw = Float64(power)
    a = Float64(alpha)
    u = Float64(bias_u)
    (isfinite(R) && R > 0.0) ||
        throw(MetaAnalysisValidationError("pre_study_odds must be positive and finite, got $pre_study_odds"))
    (isfinite(pw) && 0.0 <= pw <= 1.0) ||
        throw(MetaAnalysisValidationError("power must lie in [0, 1], got $power"))
    (isfinite(a) && 0.0 < a < 1.0) ||
        throw(MetaAnalysisValidationError("alpha must lie in (0, 1), got $alpha"))
    (isfinite(u) && 0.0 <= u <= 1.0) ||
        throw(MetaAnalysisValidationError("bias_u must lie in [0, 1], got $bias_u"))
    beta = 1.0 - pw
    num = pw * R + u * beta * R
    den = R + a - beta * R + u - u * a + u * beta * R
    return num / den
end

"""
    WinnersCurseResult

Truncated-normal conditional maximum-likelihood winner's curse bias adjustment for a
statistically significant primary discovery (Hedges 1984; Zhong & Prentice 2008; Button
et al. 2013), returned by [`winners_curse_shrinkage`](@ref).

# Fields
- `observed_estimate::Float64`, `se::Float64`: reported effect size and standard error.
- `shrunk_estimate::Float64`: bias-corrected conditional MLE estimate.
- `shrinkage_ratio::Float64`: `shrunk_estimate / observed_estimate`.
- `inflation_factor::Float64`: `abs(observed_estimate / shrunk_estimate)` (`Inf` if
  `shrunk_estimate == 0`).
- `significant::Bool`: whether `observed_estimate` crosses the significance threshold.
- `z_crit::Float64`, `alpha::Float64`, `two_sided::Bool`.
- `naive_power::Float64`, `shrunk_power::Float64`: implied power at the naive vs shrunk
  effect size under the original `se`.
"""
struct WinnersCurseResult
    observed_estimate::Float64
    se::Float64
    shrunk_estimate::Float64
    shrinkage_ratio::Float64
    inflation_factor::Float64
    significant::Bool
    z_crit::Float64
    alpha::Float64
    two_sided::Bool
    naive_power::Float64
    shrunk_power::Float64
end

function Base.show(io::IO, r::WinnersCurseResult)
    print(
        io, "WinnersCurseResult(obs=", round(r.observed_estimate; sigdigits = 4),
        ", shrunk=", round(r.shrunk_estimate; sigdigits = 4),
        ", shrinkage=", round(100.0 * r.shrinkage_ratio; digits = 1), "%",
        ", inflation=", round(r.inflation_factor; sigdigits = 3), "×)"
    )
    return nothing
end

function _trunc_normal_mean_exceed(theta::Float64, se::Float64, c::Float64, two_sided::Bool)::Float64
    nd = Distributions.Normal()
    a = (c - theta) / se
    if two_sided
        b = (-c - theta) / se
        p_upper = Distributions.ccdf(nd, a)
        p_lower = Distributions.cdf(nd, b)
        denom = p_upper + p_lower
        denom <= 1.0e-300 && return theta >= 0.0 ? c : -c
        return theta + se * (Distributions.pdf(nd, a) - Distributions.pdf(nd, b)) / denom
    else
        p_upper = Distributions.ccdf(nd, a)
        p_upper <= 1.0e-300 && return c
        return theta + se * Distributions.pdf(nd, a) / p_upper
    end
end

function _exact_normal_power(effect::Float64, se::Float64, zc::Float64, two_sided::Bool)::Float64
    nd = Distributions.Normal()
    ncp = effect / se
    if two_sided
        return Distributions.ccdf(nd, zc - abs(ncp)) + Distributions.cdf(nd, -zc - abs(ncp))
    else
        return Distributions.ccdf(nd, zc - ncp)
    end
end

"""
    winners_curse_shrinkage(estimate, se; alpha = 0.05, two_sided = true) -> WinnersCurseResult

Correct a statistically significant primary study estimate for winner's curse (significance
filtering bias) by solving the truncated-normal conditional MLE equation
`E[Y | |Y| >= z_crit * se; theta] = estimate` (Zhong & Prentice 2008).

If `estimate` does not cross the significance threshold `z_crit * se`, no truncation bias
adjustment is applied (`shrunk_estimate == estimate`, `significant == false`).
"""
function winners_curse_shrinkage(
        estimate::Real,
        se::Real;
        alpha::Real = 0.05,
        two_sided::Bool = true
    )::WinnersCurseResult
    y = Float64(estimate)
    s = Float64(se)
    af = Float64(alpha)
    isfinite(y) ||
        throw(MetaAnalysisValidationError("estimate must be finite, got $estimate"))
    (isfinite(s) && s > 0.0) ||
        throw(MetaAnalysisValidationError("se must be positive and finite, got $se"))
    (isfinite(af) && 0.0 < af < 1.0) ||
        throw(MetaAnalysisValidationError("alpha must lie in (0, 1), got $alpha"))

    nd = Distributions.Normal()
    zc = two_sided ? Distributions.quantile(nd, 1.0 - 0.5 * af) : Distributions.quantile(nd, 1.0 - af)
    c = zc * s
    sig = two_sided ? (abs(y) >= c) : (y >= c)
    naive_pw = _exact_normal_power(y, s, zc, two_sided)

    if !sig
        return WinnersCurseResult(y, s, y, 1.0, 1.0, false, zc, af, two_sided, naive_pw, naive_pw)
    end

    # Conditional expectation E[Y | sig; theta] is strictly increasing in theta
    sgn = two_sided ? (y >= 0.0 ? 1.0 : -1.0) : 1.0
    y_abs = sgn * y
    f = th -> _trunc_normal_mean_exceed(th, s, c, two_sided) - y_abs
    lo = two_sided ? 0.0 : -10.0 * s - abs(y)
    hi = y_abs + 2.0 * s
    while f(lo) > 0.0
        lo -= max(2.0 * s, abs(lo))
    end
    while f(hi) < 0.0
        hi += max(2.0 * s, abs(hi))
    end
    theta_abs = _brent_root(f, lo, hi; tol = 1.0e-12)
    shrunk = sgn * theta_abs
    ratio = y != 0.0 ? shrunk / y : 1.0
    infl = shrunk != 0.0 ? abs(y / shrunk) : Inf
    shrunk_pw = _exact_normal_power(shrunk, s, zc, two_sided)

    return WinnersCurseResult(
        y, s, shrunk, ratio, infl, true, zc, af, two_sided, naive_pw, shrunk_pw
    )
end

"""
    ReplicationPowerResult

Power analysis for a planned replication study, optionally incorporating between-site
heterogeneity (`tau2`) via predictive power integration, returned by
[`replication_power`](@ref).

# Fields
- `effect::Float64`: assumed target effect size.
- `rep_se::Float64`: sampling standard error of the replication study.
- `tau2::Float64`: between-site heterogeneity variance.
- `alpha::Float64`, `two_sided::Bool`.
- `power::Float64`: exact statistical power (averaged over `N(effect, tau2)` when
  `tau2 > 0`).
- `required_se_80::Float64`, `required_se_90::Float64`: replication sampling SE needed to
  reach 80% and 90% power under the homogeneous effect `effect`.
- `required_n_ratio_80::Float64`, `required_n_ratio_90::Float64`: required replication
  sample-size multiplier `(orig_se / required_se)^2` relative to the original `se`.
"""
struct ReplicationPowerResult
    effect::Float64
    rep_se::Float64
    tau2::Float64
    alpha::Float64
    two_sided::Bool
    power::Float64
    required_se_80::Float64
    required_se_90::Float64
    required_n_ratio_80::Float64
    required_n_ratio_90::Float64
end

function Base.show(io::IO, r::ReplicationPowerResult)
    print(
        io, "ReplicationPowerResult(effect=", round(r.effect; sigdigits = 4),
        ", rep_se=", round(r.rep_se; sigdigits = 4),
        ", power=", round(100.0 * r.power; digits = 1), "%",
        ", n_ratio_80=", round(r.required_n_ratio_80; sigdigits = 3), "×)"
    )
    return nothing
end

"""
    replication_power(effect, se; n_orig = nothing, n_rep = nothing, rep_se = nothing,
                      alpha = 0.05, two_sided = true, tau2 = 0.0) -> ReplicationPowerResult

Compute exact statistical power of a replication study with sampling SE `rep_se` (or
`se * sqrt(n_orig / n_rep)` when sample sizes are given, defaulting to `se` for an
equal-sized direct replication), together with the sample-size ratios required to achieve
80% and 90% power.

When `tau2 > 0`, computes the predictive replication power marginalizing the site-specific
true effect `theta_rep ~ Normal(effect, tau2)`:
`P(|Y_rep| / rep_se >= z_crit) = P(|Normal(effect, rep_se^2 + tau2)| >= z_crit * rep_se)`.
"""
function replication_power(
        effect::Real,
        se::Real;
        n_orig::Union{Nothing, Real} = nothing,
        n_rep::Union{Nothing, Real} = nothing,
        rep_se::Union{Nothing, Real} = nothing,
        alpha::Real = 0.05,
        two_sided::Bool = true,
        tau2::Real = 0.0
    )::ReplicationPowerResult
    eff = Float64(effect)
    s0 = Float64(se)
    af = Float64(alpha)
    t2 = Float64(tau2)
    isfinite(eff) || throw(MetaAnalysisValidationError("effect must be finite, got $effect"))
    (isfinite(s0) && s0 > 0.0) ||
        throw(MetaAnalysisValidationError("se must be positive and finite, got $se"))
    (isfinite(af) && 0.0 < af < 1.0) ||
        throw(MetaAnalysisValidationError("alpha must lie in (0, 1), got $alpha"))
    (isfinite(t2) && t2 >= 0.0) ||
        throw(MetaAnalysisValidationError("tau2 must be nonnegative and finite, got $tau2"))

    s_rep = if rep_se !== nothing
        sr = Float64(rep_se)
        (isfinite(sr) && sr > 0.0) ||
            throw(MetaAnalysisValidationError("rep_se must be positive and finite, got $rep_se"))
        sr
    elseif n_orig !== nothing && n_rep !== nothing
        no = Float64(n_orig)
        nr = Float64(n_rep)
        (isfinite(no) && no > 0.0 && isfinite(nr) && nr > 0.0) ||
            throw(MetaAnalysisValidationError("n_orig and n_rep must be positive and finite"))
        s0 * sqrt(no / nr)
    elseif n_orig === nothing && n_rep === nothing
        s0
    else
        throw(MetaAnalysisValidationError("specify both `n_orig` and `n_rep`, or `rep_se`"))
    end

    nd = Distributions.Normal()
    zc = two_sided ? Distributions.quantile(nd, 1.0 - 0.5 * af) : Distributions.quantile(nd, 1.0 - af)
    crit_y = zc * s_rep
    sd_total = sqrt(s_rep^2 + t2)
    pw = if two_sided
        Distributions.ccdf(nd, (crit_y - eff) / sd_total) +
            Distributions.cdf(nd, (-crit_y - eff) / sd_total)
    else
        Distributions.ccdf(nd, (crit_y - eff) / sd_total)
    end

    z80 = Distributions.quantile(nd, 0.8)
    z90 = Distributions.quantile(nd, 0.9)
    abs_eff = abs(eff)
    req_se_80 = abs_eff > 0.0 ? abs_eff / (zc + z80) : 0.0
    req_se_90 = abs_eff > 0.0 ? abs_eff / (zc + z90) : 0.0
    ratio_80 = req_se_80 > 0.0 ? (s0 / req_se_80)^2 : Inf
    ratio_90 = req_se_90 > 0.0 ? (s0 / req_se_90)^2 : Inf

    return ReplicationPowerResult(
        eff, s_rep, t2, af, two_sided, pw, req_se_80, req_se_90, ratio_80, ratio_90
    )
end
