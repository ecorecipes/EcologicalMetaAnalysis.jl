# Meta-regression (metafor::rma(mods=...)), multilevel & phylogenetic REML/ML meta-analysis
# (metafor::rma.mv) with Nakagawa & Santos (2012) partitioned I^2, and Pustejovsky & Tipton
# (2018) / clubSandwich CR2 bias-reduced linearization with Satterthwaite degrees of freedom.

# ==============================================================================
# 1. Meta-Regression (Univariate Heterogeneity with Moderators X)
# ==============================================================================

function _prepare_design_matrix(
        X_in::AbstractVecOrMat{<:Real},
        k::Int,
        add_intercept::Union{Bool, Symbol},
        moderator_names::Union{Nothing, AbstractVector{<:AbstractString}}
    )::Tuple{Matrix{Float64}, Bool, Vector{String}}
    X_raw = X_in isa AbstractVector ? reshape(Float64.(X_in), k, 1) : Float64.(Matrix(X_in))
    size(X_raw, 1) == k ||
        throw(
        MetaAnalysisValidationError(
            "design matrix X has $(size(X_raw, 1)) rows, expected $k"
        )
    )
    all(isfinite, X_raw) ||
        throw(MetaAnalysisValidationError("design matrix X must contain only finite values"))

    has_first_ones = size(X_raw, 2) >= 1 && all(x -> x == 1.0, view(X_raw, :, 1))
    prepend_int = if add_intercept === :auto
        !has_first_ones
    elseif add_intercept isa Bool
        add_intercept
    else
        throw(
            MetaAnalysisValidationError(
                "add_intercept must be :auto, true, or false; got $add_intercept"
            )
        )
    end

    X = prepend_int ? hcat(ones(Float64, k), X_raw) : X_raw
    p = size(X, 2)
    p >= 1 || throw(MetaAnalysisValidationError("design matrix X must have at least 1 column"))
    has_intercept = prepend_int || any(j -> all(x -> x == 1.0, view(X, :, j)), 1:p)

    names = if moderator_names === nothing
        if prepend_int
            vcat(String["intercept"], String["x$j" for j in 1:size(X_raw, 2)])
        elseif has_first_ones
            vcat(String["intercept"], String["x$j" for j in 1:(p - 1)])
        else
            String["x$j" for j in 1:p]
        end
    else
        mnames = String[String(s) for s in moderator_names]
        if length(mnames) == p
            mnames
        elseif prepend_int && length(mnames) == size(X_raw, 2)
            vcat(String["intercept"], mnames)
        else
            throw(
                MetaAnalysisValidationError(
                    "moderator_names length ($(length(mnames))) must equal number of columns ($p) or raw moderators ($(size(X_raw, 2)))"
                )
            )
        end
    end

    LinearAlgebra.rank(X) == p ||
        throw(MetaAnalysisValidationError("design matrix X is rank-deficient (rank $(LinearAlgebra.rank(X)) < $p)"))

    return X, has_intercept, names
end

function _mr_eval(
        yi::Vector{Float64}, vi::Vector{Float64}, X::Matrix{Float64}, tau2::Float64
    )
    k, p = size(X)
    w = Vector{Float64}(undef, k)
    logdet_v = 0.0
    @inbounds for i in 1:k
        vt = vi[i] + tau2
        w[i] = 1.0 / vt
        logdet_v += log(vt)
    end
    WX = similar(X)
    @inbounds for j in 1:p, i in 1:k
        WX[i, j] = w[i] * X[i, j]
    end
    A = X' * WX
    F = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(A))
    A_inv = inv(F)
    beta = F \ (WX' * yi)
    r = yi - X * beta
    wr = w .* r
    qe = LinearAlgebra.dot(r, wr)
    logdet_xwx = LinearAlgebra.logdet(F)
    # P = diag(w) - WX * A_inv * WX'
    # tr(P) = sum(w) - tr(A_inv * (WX' * WX))
    tr_p = sum(w) - LinearAlgebra.tr(A_inv * (WX' * WX))
    # Py = wr => (Py)'(Py) = sum(wr.^2)
    py2 = LinearAlgebra.dot(wr, wr)
    return (; w, WX, A_inv, beta, r, wr, qe, logdet_v, logdet_xwx, tr_p, py2)
end

function _mr_reml_ll(
        yi::Vector{Float64}, vi::Vector{Float64}, X::Matrix{Float64}, tau2::Float64
    )::Float64
    k, p = size(X)
    st = _mr_eval(yi, vi, X, tau2)
    logdet_xtx = LinearAlgebra.logdet(LinearAlgebra.cholesky(LinearAlgebra.Symmetric(X' * X)))
    return -0.5 * (k - p) * log(2.0 * pi) + 0.5 * logdet_xtx - 0.5 * st.logdet_v -
        0.5 * st.logdet_xwx - 0.5 * st.qe
end

function _mr_ml_ll(
        yi::Vector{Float64}, vi::Vector{Float64}, X::Matrix{Float64}, tau2::Float64
    )::Float64
    k = length(yi)
    st = _mr_eval(yi, vi, X, tau2)
    return -0.5 * k * log(2.0 * pi) - 0.5 * st.logdet_v - 0.5 * st.qe
end

function _mr_tau2_dl(yi::Vector{Float64}, vi::Vector{Float64}, X::Matrix{Float64})::Float64
    k, p = size(X)
    k <= p && return 0.0
    st = _mr_eval(yi, vi, X, 0.0)
    st.tr_p <= 0.0 && return 0.0
    return max(0.0, (st.qe - (k - p)) / st.tr_p)
end

function _mr_tau2_he(yi::Vector{Float64}, vi::Vector{Float64}, X::Matrix{Float64})::Float64
    k, p = size(X)
    k <= p && return 0.0
    F = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(X' * X))
    beta_ols = F \ (X' * yi)
    r_ols = yi - X * beta_ols
    rss = LinearAlgebra.dot(r_ols, r_ols)
    X_inv = F \ X'
    # tr((I - H_ols) * diag(vi)) = sum_i (1 - h_ii) * vi[i]
    tr_mv = 0.0
    @inbounds for i in 1:k
        hii = 0.0
        for j in 1:p
            hii += X[i, j] * X_inv[j, i]
        end
        tr_mv += (1.0 - hii) * vi[i]
    end
    return max(0.0, (rss - tr_mv) / (k - p))
end

function _mr_tau2_sj(yi::Vector{Float64}, vi::Vector{Float64}, X::Matrix{Float64})::Float64
    k, p = size(X)
    k <= p && return 0.0
    F = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(X' * X))
    r_ols = yi - X * (F \ (X' * yi))
    tau2_0 = LinearAlgebra.dot(r_ols, r_ols) / k
    tau2_0 <= 0.0 && return 0.0
    w_sj = Float64[1.0 / (vi[i] / tau2_0 + 1.0) for i in 1:k]
    WX = X .* w_sj
    Fsj = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(X' * WX))
    r_sj = yi - X * (Fsj \ (WX' * yi))
    qe_sj = sum(w_sj[i] * r_sj[i]^2 for i in 1:k)
    return max(0.0, qe_sj / (k - p))
end

function _mr_tau2_pm(yi::Vector{Float64}, vi::Vector{Float64}, X::Matrix{Float64})::Float64
    k, p = size(X)
    k <= p && return 0.0
    target = Float64(k - p)
    q0 = _mr_eval(yi, vi, X, 0.0).qe
    q0 <= target && return 0.0
    hi = max(1.0, 2.0 * _mr_tau2_dl(yi, vi, X), 2.0 * Statistics.var(yi; corrected = false))
    for _ in 1:80
        _mr_eval(yi, vi, X, hi).qe < target && break
        hi *= 2.0
    end
    return max(0.0, _brent_root(t -> _mr_eval(yi, vi, X, t).qe - target, 0.0, hi; tol = 1.0e-13))
end

function _mr_tau2_likelihood(
        yi::Vector{Float64}, vi::Vector{Float64}, X::Matrix{Float64}, is_reml::Bool
    )::Float64
    k, p = size(X)
    k <= p && return 0.0
    ll_fn(t) = is_reml ? _mr_reml_ll(yi, vi, X, t) : _mr_ml_ll(yi, vi, X, t)

    tau2 = max(0.0, _mr_tau2_dl(yi, vi, X))
    if tau2 == 0.0
        st0 = _mr_eval(yi, vi, X, 0.0)
        sc0 = is_reml ? 0.5 * (st0.py2 - st0.tr_p) : 0.5 * (st0.py2 - sum(st0.w))
        if sc0 > 0.0
            tau2 = max(1.0e-6, 0.1 * Statistics.median(vi))
        end
    end

    for _ in 1:200
        st = _mr_eval(yi, vi, X, tau2)
        score = is_reml ? 0.5 * (st.py2 - st.tr_p) : 0.5 * (st.py2 - sum(st.w))
        if tau2 == 0.0 && score <= 0.0
            break
        end
        info = if is_reml
            P = LinearAlgebra.Diagonal(st.w) - st.WX * st.A_inv * st.WX'
            0.5 * sum(abs2, P)
        else
            0.5 * sum(abs2, st.w)
        end
        info <= 0.0 && break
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

    ll_best = ll_fn(tau2)
    t_best = tau2
    if ll_fn(0.0) > ll_best
        ll_best = ll_fn(0.0)
        t_best = 0.0
    end
    upper = max(1.0, 10.0 * max(t_best, _mr_tau2_he(yi, vi, X), Statistics.var(yi)))
    opt = Optim.optimize(t -> -ll_fn(t), 0.0, upper, Optim.Brent(); abs_tol = 1.0e-13)
    t_opt = Optim.minimizer(opt)
    if ll_fn(t_opt) > ll_best
        t_best = t_opt
    end
    if ll_fn(0.0) >= ll_fn(t_best) - 1.0e-15
        t_best = 0.0
    end
    return max(0.0, t_best)
end

"""
    MetaRegressionResult

Immutable result of a fixed- or mixed-effects meta-regression fitted by
[`fit_meta_regression`](@ref) (parity with CRAN `metafor::rma(yi, vi, mods = ~ ...)`).

# Key Fields
- `method::Symbol`, `hksj::Bool`, `level::Float64`, `k::Int`, `p::Int`,
  `has_intercept::Bool`.
- `yi::Vector{Float64}`, `vi::Vector{Float64}`, `X::Matrix{Float64}`,
  `moderator_names::Vector{String}`, `study_labels::Vector{String}`.
- `beta::Vector{Float64}`, `se::Vector{Float64}`, `vcov::Matrix{Float64}`: regression
  coefficients, standard errors, and covariance matrix.
- `ci_lower::Vector{Float64}`, `ci_upper::Vector{Float64}`, `z_or_t::Vector{Float64}`,
  `df::Float64`, `pval::Vector{Float64}`: per-coefficient inference.
- `QM::Float64`, `QM_df::Int`, `QM_pval::Float64`: omnibus Wald test of moderators
  (chi-squared when `hksj == false`, F-test with `(QM_df, k - p)` when `hksj == true`).
- `QE::Float64`, `QE_df::Int`, `QE_pval::Float64`: test for residual heterogeneity.
- `tau2::Float64`, `tau::Float64`: residual heterogeneity variance and SD.
- `R2::Float64`: proportion of heterogeneity accounted for (`max(0, 1 - tau2 / tau2_null)`,
  in `[0, 1]`; equals `metafor`'s `R2 / 100`).
- `I2::Float64`, `H2::Float64`: residual heterogeneity proportion `[0, 1]` and ratio.
- `loglik::Float64`: model log-likelihood.
"""
struct MetaRegressionResult
    method::Symbol
    hksj::Bool
    level::Float64
    k::Int
    p::Int
    has_intercept::Bool
    yi::Vector{Float64}
    vi::Vector{Float64}
    X::Matrix{Float64}
    moderator_names::Vector{String}
    study_labels::Vector{String}
    beta::Vector{Float64}
    se::Vector{Float64}
    vcov::Matrix{Float64}
    ci_lower::Vector{Float64}
    ci_upper::Vector{Float64}
    z_or_t::Vector{Float64}
    df::Float64
    pval::Vector{Float64}
    QM::Float64
    QM_df::Int
    QM_pval::Float64
    QE::Float64
    QE_df::Int
    QE_pval::Float64
    tau2::Float64
    tau::Float64
    R2::Float64
    I2::Float64
    H2::Float64
    loglik::Float64
end

function Base.show(io::IO, r::MetaRegressionResult)
    print(
        io, "MetaRegressionResult(:", r.method,
        r.hksj ? ", hksj=true" : "",
        ", k=", r.k, ", p=", r.p,
        ", tau2=", round(r.tau2; sigdigits = 4),
        ", R2=", round(100.0 * r.R2; digits = 1), "%",
        ", QM=", round(r.QM; sigdigits = 4),
        " (p=", round(r.QM_pval; sigdigits = 3), "))"
    )
    return nothing
end

"""
    fit_meta_regression(yi, vi, X; method = :REML, hksj = false, level = 0.95,
                        add_intercept = :auto, moderator_names = nothing,
                        study_labels = nothing) -> MetaRegressionResult
    fit_meta_regression(tbl::EffectSizeTable, X; kwargs...) -> MetaRegressionResult

Fit a fixed- or mixed-effects meta-regression with moderator design matrix `X`, matching
CRAN `metafor::rma(yi, vi, mods = ~ ...)`.

When `add_intercept = :auto` (default), a leading column of ones is automatically prepended
unless column 1 of `X` is already identically `1.0`. Pass `add_intercept = false` to fit
a no-intercept model or `add_intercept = true` to always prepend an intercept.
"""
function fit_meta_regression(
        yi::AbstractVector{<:Real},
        vi::AbstractVector{<:Real},
        X::AbstractVecOrMat{<:Real};
        method::Symbol = :REML,
        hksj::Bool = false,
        level::Real = 0.95,
        add_intercept::Union{Bool, Symbol} = :auto,
        moderator_names::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
        study_labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing
    )::MetaRegressionResult
    method in VALID_META_METHODS ||
        throw(
        MetaAnalysisValidationError(
            "invalid method :$method; expected one of $VALID_META_METHODS"
        )
    )
    lvl = _validate_level(level)
    yv, vv = _validate_yi_vi(yi, vi; min_k = 2)
    k = length(yv)
    Xm, has_int, mnames = _prepare_design_matrix(X, k, add_intercept, moderator_names)
    p = size(Xm, 2)
    k > p ||
        throw(
        MetaAnalysisValidationError(
            "meta-regression requires k ($k) > number of parameters p ($p)"
        )
    )
    labels = _normalize_study_labels(study_labels, k)

    # Residual heterogeneity Q_E under FE
    st0 = _mr_eval(yv, vv, Xm, 0.0)
    QE = st0.qe
    QE_df = k - p
    QE_pval = Distributions.ccdf(Distributions.Chisq(QE_df), QE)

    tau2 = if method === :FE
        0.0
    elseif method === :DL
        _mr_tau2_dl(yv, vv, Xm)
    elseif method === :HE
        _mr_tau2_he(yv, vv, Xm)
    elseif method === :SJ
        _mr_tau2_sj(yv, vv, Xm)
    elseif method === :PM
        _mr_tau2_pm(yv, vv, Xm)
    elseif method === :REML
        _mr_tau2_likelihood(yv, vv, Xm, true)
    else # :ML
        _mr_tau2_likelihood(yv, vv, Xm, false)
    end
    tau = sqrt(tau2)

    st = _mr_eval(yv, vv, Xm, tau2)
    beta = st.beta
    vcov_base = Matrix{Float64}(st.A_inv)
    if hksj
        q_scale = st.qe / (k - p)
        vcov = q_scale * vcov_base
        df = Float64(k - p)
        dist = Distributions.TDist(k - p)
        crit = Distributions.quantile(dist, 1.0 - 0.5 * (1.0 - lvl))
    else
        vcov = vcov_base
        df = Inf
        dist = Distributions.Normal()
        crit = Distributions.quantile(dist, 1.0 - 0.5 * (1.0 - lvl))
    end
    se = Float64[sqrt(max(0.0, vcov[j, j])) for j in 1:p]
    z_or_t = Float64[se[j] > 0.0 ? beta[j] / se[j] : 0.0 for j in 1:p]
    pval = Float64[2.0 * Distributions.ccdf(dist, abs(z_or_t[j])) for j in 1:p]
    ci_l = Float64[beta[j] - crit * se[j] for j in 1:p]
    ci_u = Float64[beta[j] + crit * se[j] for j in 1:p]

    # Omnibus moderator test Q_M (excluding intercept when present and p >= 2)
    mod_idx = (has_int && p >= 2) ? collect(2:p) : collect(1:p)
    bm = beta[mod_idx]
    Vm = vcov[mod_idx, mod_idx]
    qm_df = length(mod_idx)
    wald = Float64(LinearAlgebra.dot(bm, Vm \ bm))
    if hksj
        QM = wald / qm_df
        QM_pval = Distributions.ccdf(Distributions.FDist(qm_df, k - p), max(0.0, QM))
    else
        QM = wald
        QM_pval = Distributions.ccdf(Distributions.Chisq(qm_df), max(0.0, QM))
    end

    # Pseudo-R^2 vs null intercept-only model
    R2 = if method === :FE
        0.0
    else
        null_fit = fit_meta_analysis(yv, vv; method, compute_tau2_ci = false)
        null_fit.tau2 > 0.0 ? max(0.0, 1.0 - tau2 / null_fit.tau2) : 0.0
    end

    # Residual I^2 and H^2
    if method === :FE
        I2 = QE > QE_df ? (QE - QE_df) / QE : 0.0
        H2 = max(1.0, QE / QE_df)
    else
        s2_typ = st0.tr_p > 0.0 ? (k - p) / st0.tr_p : 0.0
        if tau2 + s2_typ > 0.0
            I2 = tau2 / (tau2 + s2_typ)
            H2 = (tau2 + s2_typ) / s2_typ
        else
            I2 = 0.0
            H2 = 1.0
        end
    end

    loglik = method === :REML ? _mr_reml_ll(yv, vv, Xm, tau2) : _mr_ml_ll(yv, vv, Xm, tau2)

    return MetaRegressionResult(
        method, hksj, lvl, k, p, has_int,
        yv, vv, Xm, mnames, labels,
        beta, se, vcov, ci_l, ci_u, z_or_t, df, pval,
        QM, qm_df, QM_pval, QE, QE_df, QE_pval,
        tau2, tau, R2, I2, H2, loglik
    )
end

function fit_meta_regression(
        tbl::EffectSizeTable, X::AbstractVecOrMat{<:Real}; kwargs...
    )::MetaRegressionResult
    return fit_meta_regression(tbl.yi, tbl.vi, X; study_labels = tbl.study_labels, kwargs...)
end

# ==============================================================================
# 2. Multilevel & Phylogenetic Meta-Analysis (REML / ML + Nakagawa-Santos I^2)
# ==============================================================================

function _grouping_matrix(groups::AbstractVector)::Matrix{Float64}
    k = length(groups)
    G = zeros(Float64, k, k)
    @inbounds for i in 1:k, j in 1:k
        if groups[i] == groups[j]
            G[i, j] = 1.0
        end
    end
    return G
end

function _build_phylo_matrix(
        phylo_corr::AbstractMatrix{<:Real},
        k::Int,
        species::Union{Nothing, AbstractVector},
        species_labels::Union{Nothing, AbstractVector}
    )::Matrix{Float64}
    n_a, m_a = size(phylo_corr)
    n_a == m_a ||
        throw(MetaAnalysisValidationError("phylo_corr must be square, got ($n_a, $m_a)"))
    A = Float64.(Matrix(phylo_corr))
    all(isfinite, A) ||
        throw(MetaAnalysisValidationError("phylo_corr must contain only finite entries"))
    maximum(abs.(A .- A')) <= 1.0e-8 ||
        throw(MetaAnalysisValidationError("phylo_corr must be symmetric"))
    A = 0.5 .* (A .+ A')
    eigmin_a = LinearAlgebra.eigmin(LinearAlgebra.Symmetric(A))
    eigmin_a >= -1.0e-8 ||
        throw(
        MetaAnalysisValidationError(
            "phylo_corr must be positive semi-definite (min eigenvalue = $eigmin_a)"
        )
    )

    if species === nothing
        n_a == k ||
            throw(
            MetaAnalysisValidationError(
                "phylo_corr size ($n_a × $n_a) must match number of studies ($k) when `species` is not provided"
            )
        )
        return A
    end

    length(species) == k ||
        throw(
        MetaAnalysisValidationError(
            "species length ($(length(species))) must equal number of observations ($k)"
        )
    )
    idx = Vector{Int}(undef, k)
    if species_labels !== nothing
        length(species_labels) == n_a ||
            throw(
            MetaAnalysisValidationError(
                "species_labels length ($(length(species_labels))) must match phylo_corr size ($n_a)"
            )
        )
        lookup = Dict{Any, Int}()
        for (j, lbl) in enumerate(species_labels)
            lookup[lbl] = j
        end
        for i in 1:k
            haskey(lookup, species[i]) ||
                throw(
                MetaAnalysisValidationError(
                    "species[$i] = $(repr(species[i])) not found in species_labels"
                )
            )
            idx[i] = lookup[species[i]]
        end
    elseif eltype(species) <: Integer
        for i in 1:k
            si = Int(species[i])
            (1 <= si <= n_a) ||
                throw(
                MetaAnalysisValidationError(
                    "species index $si out of range 1:$n_a at observation $i"
                )
            )
            idx[i] = si
        end
    else
        uniq = unique(species)
        length(uniq) <= n_a ||
            throw(
            MetaAnalysisValidationError(
                "found $(length(uniq)) unique species for ($n_a × $n_a) phylo_corr; pass species_labels"
            )
        )
        lookup = Dict{Any, Int}(u => j for (j, u) in enumerate(uniq))
        for i in 1:k
            idx[i] = lookup[species[i]]
        end
    end

    Gp = Matrix{Float64}(undef, k, k)
    @inbounds for j in 1:k, i in 1:k
        Gp[i, j] = A[idx[i], idx[j]]
    end
    return Gp
end

function _mv_ll_and_grad!(
        grad_out::Union{Nothing, Vector{Float64}},
        theta::Vector{Float64},
        yi::Vector{Float64},
        vi::Vector{Float64},
        X::Matrix{Float64},
        Gs::Vector{Matrix{Float64}},
        is_reml::Bool
    )::Float64
    k, p = size(X)
    m = length(Gs)
    V = Matrix{Float64}(LinearAlgebra.Diagonal(vi))
    @inbounds for r in 1:m
        sr = theta[r]
        sr < 0.0 && return -Inf
        if sr > 0.0
            Gr = Gs[r]
            for j in 1:k, i in 1:k
                V[i, j] += sr * Gr[i, j]
            end
        end
    end
    F = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(V); check = false)
    LinearAlgebra.issuccess(F) || return -Inf
    logdet_v = LinearAlgebra.logdet(F)
    VinvX = F \ X
    XtVinvX = X' * VinvX
    Fx = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(XtVinvX); check = false)
    LinearAlgebra.issuccess(Fx) || return -Inf
    logdet_xvx = LinearAlgebra.logdet(Fx)
    Vinvy = F \ yi
    beta = Fx \ (X' * Vinvy)
    resid = yi - X * beta
    Py = F \ resid
    quad = LinearAlgebra.dot(resid, Py)
    ll = if is_reml
        logdet_xtx = LinearAlgebra.logdet(LinearAlgebra.cholesky(LinearAlgebra.Symmetric(X' * X)))
        -0.5 * (k - p) * log(2.0 * pi) + 0.5 * logdet_xtx - 0.5 * logdet_v -
            0.5 * logdet_xvx - 0.5 * quad
    else
        -0.5 * k * log(2.0 * pi) - 0.5 * logdet_v - 0.5 * quad
    end
    if grad_out !== nothing
        Vinv = inv(F)
        P = is_reml ? (Vinv - VinvX * (Fx \ VinvX')) : Vinv
        @inbounds for r in 1:m
            Gr = Gs[r]
            # tr(P * Gr) = sum(P .* Gr) since both are symmetric
            tr_pg = 0.0
            for j in 1:k, i in 1:k
                tr_pg += P[i, j] * Gr[i, j]
            end
            quad_g = LinearAlgebra.dot(Py, Gr * Py)
            grad_out[r] = 0.5 * (quad_g - tr_pg)
        end
    end
    return ll
end

function _optimize_mv_components(
        yi::Vector{Float64},
        vi::Vector{Float64},
        X::Matrix{Float64},
        Gs::Vector{Matrix{Float64}},
        is_reml::Bool
    )::Tuple{Vector{Float64}, Float64}
    m = length(Gs)
    m == 0 && return Float64[], _mv_ll_and_grad!(nothing, Float64[], yi, vi, X, Gs, is_reml)

    # Initial total variance hint from univariate REML / residual variance
    t_init = max(1.0e-3, _mr_tau2_dl(yi, vi, X), 0.25 * Statistics.var(yi))
    lower = zeros(Float64, m)
    upper = fill(max(100.0, 100.0 * t_init, 100.0 * Statistics.var(yi)), m)

    function neg_ll(th::Vector{Float64})::Float64
        val = _mv_ll_and_grad!(nothing, th, yi, vi, X, Gs, is_reml)
        return isfinite(val) ? -val : 1.0e30
    end
    function neg_grad!(g::Vector{Float64}, th::Vector{Float64})
        val = _mv_ll_and_grad!(g, th, yi, vi, X, Gs, is_reml)
        if !isfinite(val)
            fill!(g, 0.0)
        else
            @inbounds for r in 1:m
                g[r] = -g[r]
            end
        end
        return nothing
    end

    # Multi-start Fminbox(LBFGS) across balanced and single-component starts
    starts = Vector{Vector{Float64}}()
    push!(starts, fill(t_init / m, m))
    for r in 1:m
        s = fill(0.05 * t_init, m)
        s[r] = t_init
        push!(starts, s)
    end
    push!(starts, fill(1.0e-4, m))

    best_th = zeros(Float64, m)
    best_ll = _mv_ll_and_grad!(nothing, best_th, yi, vi, X, Gs, is_reml)

    opts = Optim.Options(; g_abstol = 1.0e-10, f_reltol = 1.0e-13, iterations = 400)
    for s0 in starts
        s_clamped = clamp.(s0, lower .+ 1.0e-8, upper .- 1.0e-8)
        res = try
            Optim.optimize(
                neg_ll, neg_grad!, lower, upper, s_clamped,
                Optim.Fminbox(Optim.LBFGS()), opts
            )
        catch
            nothing
        end
        if res !== nothing
            cand = max.(0.0, Optim.minimizer(res))
            ll_c = _mv_ll_and_grad!(nothing, cand, yi, vi, X, Gs, is_reml)
            if ll_c > best_ll
                best_ll = ll_c
                best_th = cand
            end
        end
    end

    # Exact boundary refinement over active subsets (m <= 3 => at most 7 non-empty subsets)
    for mask in 1:((1 << m) - 1)
        active = Int[r for r in 1:m if ((mask >> (r - 1)) & 1) == 1]
        length(active) == m && continue
        Gs_sub = Matrix{Float64}[Gs[r] for r in active]
        n_act = length(active)
        lo_sub = zeros(Float64, n_act)
        hi_sub = Float64[upper[r] for r in active]
        s_sub = Vector{Float64}(undef, n_act)
        for j in 1:n_act
            r = active[j]
            s_sub[j] = max(1.0e-5, best_th[r] > 1.0e-6 ? best_th[r] : t_init / n_act)
        end
        res_sub = _optimize_mv_subset(yi, vi, X, Gs_sub, lo_sub, hi_sub, s_sub, is_reml, opts)
        if res_sub !== nothing
            u_opt = max.(0.0, Optim.minimizer(res_sub))
            cand = zeros(Float64, m)
            for (j, r) in enumerate(active)
                cand[r] = u_opt[j]
            end
            ll_c = _mv_ll_and_grad!(nothing, cand, yi, vi, X, Gs, is_reml)
            if ll_c > best_ll
                best_ll = ll_c
                best_th = cand
            end
        end
    end

    # Snap negligible numerical noise (< 1e-11) to exact zero if LL does not decrease
    snapped = Vector{Float64}(undef, m)
    for r in 1:m
        snapped[r] = best_th[r] < 1.0e-11 ? 0.0 : best_th[r]
    end
    ll_snap = _mv_ll_and_grad!(nothing, snapped, yi, vi, X, Gs, is_reml)
    if ll_snap >= best_ll - 1.0e-12
        best_th = snapped
        best_ll = ll_snap
    end

    return _polish_mv_fisher(best_th, best_ll, yi, vi, X, Gs, is_reml)
end

function _optimize_mv_subset(
        yi::Vector{Float64},
        vi::Vector{Float64},
        X::Matrix{Float64},
        Gs_sub::Vector{Matrix{Float64}},
        lo_sub::Vector{Float64},
        hi_sub::Vector{Float64},
        s_sub::Vector{Float64},
        is_reml::Bool,
        opts::Optim.Options
    )
    na = length(Gs_sub)
    function f_sub(u::Vector{Float64})::Float64
        v = _mv_ll_and_grad!(nothing, u, yi, vi, X, Gs_sub, is_reml)
        return isfinite(v) ? -v : 1.0e30
    end
    function g_sub!(g::Vector{Float64}, u::Vector{Float64})
        v = _mv_ll_and_grad!(g, u, yi, vi, X, Gs_sub, is_reml)
        if !isfinite(v)
            fill!(g, 0.0)
        else
            for j in 1:na
                g[j] = -g[j]
            end
        end
        return nothing
    end
    return try
        Optim.optimize(
            f_sub, g_sub!, lo_sub, hi_sub,
            clamp.(s_sub, lo_sub .+ 1.0e-8, hi_sub .- 1.0e-8),
            Optim.Fminbox(Optim.LBFGS()), opts
        )
    catch
        nothing
    end
end

function _polish_mv_fisher(
        th_in::Vector{Float64},
        ll_in::Float64,
        yi::Vector{Float64},
        vi::Vector{Float64},
        X::Matrix{Float64},
        Gs::Vector{Matrix{Float64}},
        is_reml::Bool
    )::Tuple{Vector{Float64}, Float64}
    m = length(Gs)
    best_th = copy(th_in)
    best_ll = ll_in
    pos_idx = Int[]
    for r in 1:m
        best_th[r] > 0.0 && push!(pos_idx, r)
    end
    isempty(pos_idx) && return best_th, best_ll

    k_n = length(yi)
    n_pos = length(pos_idx)
    g_full = zeros(Float64, m)
    for _ in 1:25
        ll_cur = _mv_ll_and_grad!(g_full, best_th, yi, vi, X, Gs, is_reml)
        g_a = Vector{Float64}(undef, n_pos)
        for j in 1:n_pos
            g_a[j] = g_full[pos_idx[j]]
        end
        maximum(abs, g_a) <= 1.0e-11 && break
        V = Matrix{Float64}(LinearAlgebra.Diagonal(vi))
        for r in 1:m
            best_th[r] > 0.0 && (V .+= best_th[r] .* Gs[r])
        end
        F = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(V); check = false)
        LinearAlgebra.issuccess(F) || break
        Vinv = inv(F)
        VinvX = F \ X
        Fx = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(X' * VinvX); check = false)
        LinearAlgebra.issuccess(Fx) || break
        P = is_reml ? (Vinv - VinvX * (Fx \ VinvX')) : Vinv
        PG = Matrix{Float64}[P * Gs[r] for r in pos_idx]
        Info = Matrix{Float64}(undef, n_pos, n_pos)
        @inbounds for b in 1:n_pos, a in 1:b
            val = 0.0
            PGa = PG[a]
            PGb = PG[b]
            for j in 1:k_n, i in 1:k_n
                val += PGa[i, j] * PGb[j, i]
            end
            Info[a, b] = 0.5 * val
            Info[b, a] = 0.5 * val
        end
        F_info = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(Info); check = false)
        LinearAlgebra.issuccess(F_info) || break
        step_a = F_info \ g_a
        alpha = 1.0
        accepted = false
        for _ in 1:20
            cand = copy(best_th)
            for (j, r) in enumerate(pos_idx)
                cand[r] = max(0.0, best_th[r] + alpha * step_a[j])
            end
            ll_c = _mv_ll_and_grad!(nothing, cand, yi, vi, X, Gs, is_reml)
            if ll_c >= ll_cur - 1.0e-15
                best_th = cand
                best_ll = ll_c
                accepted = true
                break
            end
            alpha *= 0.5
        end
        accepted || break
        maximum(abs, step_a) * alpha <= 1.0e-13 && break
    end
    return best_th, best_ll
end

"""
    MultilevelMetaResult

Immutable result of a multilevel and/or phylogenetic random-effects meta-analysis fitted by
[`fit_multilevel_meta`](@ref) (parity with CRAN `metafor::rma.mv`), reporting Nakagawa &
Santos (2012) partitioned heterogeneity (`I2_total`, `I2_between`, `I2_within`,
`I2_phylo`).

# Key Fields
- `method::Symbol`: `:REML` or `:ML`.
- `level::Float64`, `k::Int`, `p::Int`, `n_clusters::Int`.
- `yi::Vector{Float64}`, `vi::Vector{Float64}`, `clusters::Vector{String}`,
  `study_labels::Vector{String}`, `X::Matrix{Float64}`, `moderator_names::Vector{String}`.
- `mu::Float64`, `se::Float64`: leading intercept estimate and SE (`beta[1]`, `se_beta[1]`).
- `beta::Vector{Float64}`, `se_beta::Vector{Float64}`, `vcov::Matrix{Float64}`,
  `ci_lower::Vector{Float64}`, `ci_upper::Vector{Float64}`, `zval::Vector{Float64}`,
  `pval::Vector{Float64}`: fixed-effects estimates and Wald inference.
- `sigma2_between::Float64`, `sigma2_within::Float64`, `sigma2_phylo::Float64`: estimated
  variance components.
- `tau2_total::Float64`: sum `sigma2_between + sigma2_within + sigma2_phylo`.
- `typical_v::Float64`: Higgins–Thompson / Nakagawa–Santos typical sampling variance.
- `I2_total::Float64`, `I2_between::Float64`, `I2_within::Float64`, `I2_phylo::Float64`:
  Nakagawa & Santos (2012) partitioned heterogeneity proportions in `[0, 1]` satisfying
  `I2_total == I2_between + I2_within + I2_phylo`.
- `H2_phylo::Float64`: phylogenetic heritability `sigma2_phylo / tau2_total` (or `0.0`
  when `tau2_total == 0`).
- `V::Matrix{Float64}`: fitted marginal covariance matrix
  `diag(vi) + sigma2_between * G_b + sigma2_within * G_w + sigma2_phylo * G_p`.
- `loglik::Float64`: fitted REML or ML log-likelihood.
"""
struct MultilevelMetaResult
    method::Symbol
    level::Float64
    k::Int
    p::Int
    n_clusters::Int
    yi::Vector{Float64}
    vi::Vector{Float64}
    clusters::Vector{String}
    study_labels::Vector{String}
    X::Matrix{Float64}
    moderator_names::Vector{String}
    mu::Float64
    se::Float64
    beta::Vector{Float64}
    se_beta::Vector{Float64}
    vcov::Matrix{Float64}
    ci_lower::Vector{Float64}
    ci_upper::Vector{Float64}
    zval::Vector{Float64}
    pval::Vector{Float64}
    sigma2_between::Float64
    sigma2_within::Float64
    sigma2_phylo::Float64
    tau2_total::Float64
    typical_v::Float64
    I2_total::Float64
    I2_between::Float64
    I2_within::Float64
    I2_phylo::Float64
    H2_phylo::Float64
    V::Matrix{Float64}
    loglik::Float64
end

function Base.show(io::IO, r::MultilevelMetaResult)
    print(
        io, "MultilevelMetaResult(:", r.method,
        ", k=", r.k, ", clusters=", r.n_clusters,
        ", mu=", round(r.mu; sigdigits = 4), " ± ", round(r.se; sigdigits = 4),
        ", sigma2=(between=", round(r.sigma2_between; sigdigits = 3),
        ", within=", round(r.sigma2_within; sigdigits = 3),
        ", phylo=", round(r.sigma2_phylo; sigdigits = 3), ")",
        ", I2_total=", round(100.0 * r.I2_total; digits = 1), "%)"
    )
    return nothing
end

"""
    fit_multilevel_meta(yi, vi, clusters; phylo_corr = nothing, species = nothing,
                        species_labels = nothing, obs_ids = nothing, X = nothing,
                        method = :REML, level = 0.95, add_intercept = :auto,
                        moderator_names = nothing, study_labels = nothing) -> MultilevelMetaResult

Fit a three-level / phylogenetic linear mixed-effects meta-analysis by REML (default) or ML,
matching CRAN `metafor::rma.mv`:

```math
V(\\sigma^2) = \\operatorname{diag}(v_i)
             + \\sigma_{\\text{between}}^2 Z_b Z_b^\\top
             + \\sigma_{\\text{within}}^2 Z_w Z_w^\\top
             + \\sigma_{\\text{phylo}}^2 Z_p A Z_p^\\top
```

and compute Nakagawa & Santos (2012) partitioned heterogeneity (`I2_total`, `I2_between`,
`I2_within`, `I2_phylo`, and phylogenetic signal `H2_phylo`).

- When `obs_ids === nothing` and clusters have repeated observations (`n_clusters < k`),
  an observation-level random effect (`Z_w Z_w' = I_k`) is automatically included,
  matching `metafor::rma.mv(..., random = ~ 1 | cluster/obs)`.
- When `phylo_corr` is supplied, either pass a `k × k` observation correlation matrix
  directly or an `n_species × n_species` phylogenetic correlation matrix together with
  `species` (and optional `species_labels`).
"""
function fit_multilevel_meta(
        yi::AbstractVector{<:Real},
        vi::AbstractVector{<:Real},
        clusters::AbstractVector;
        phylo_corr::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
        species::Union{Nothing, AbstractVector} = nothing,
        species_labels::Union{Nothing, AbstractVector} = nothing,
        obs_ids::Union{Nothing, AbstractVector} = nothing,
        X::Union{Nothing, AbstractVecOrMat{<:Real}} = nothing,
        method::Symbol = :REML,
        level::Real = 0.95,
        add_intercept::Union{Bool, Symbol} = :auto,
        moderator_names::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
        study_labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing
    )::MultilevelMetaResult
    method in (:REML, :ML) ||
        throw(
        MetaAnalysisValidationError(
            "fit_multilevel_meta method must be :REML or :ML, got :$method"
        )
    )
    lvl = _validate_level(level)
    yv, vv = _validate_yi_vi(yi, vi; min_k = 2)
    k = length(yv)
    length(clusters) == k ||
        throw(
        MetaAnalysisValidationError(
            "clusters length ($(length(clusters))) must equal number of observations ($k)"
        )
    )
    cl_str = String[string(c) for c in clusters]
    n_clusters = length(unique(cl_str))
    labels = _normalize_study_labels(study_labels, k)

    Xm, mnames = if X === nothing
        ones(Float64, k, 1), String["intercept"]
    else
        xm, _, mn = _prepare_design_matrix(X, k, add_intercept, moderator_names)
        xm, mn
    end
    p = size(Xm, 2)
    k > p ||
        throw(
        MetaAnalysisValidationError(
            "multilevel meta-analysis requires k ($k) > p ($p)"
        )
    )

    Gs = Matrix{Float64}[]
    comp_kinds = Symbol[]

    # 1. Between-cluster component
    Gb = _grouping_matrix(cl_str)
    push!(Gs, Gb)
    push!(comp_kinds, :between)

    # 2. Within-cluster / observation-level component
    if obs_ids !== nothing
        length(obs_ids) == k ||
            throw(
            MetaAnalysisValidationError(
                "obs_ids length ($(length(obs_ids))) must equal number of observations ($k)"
            )
        )
        Gw = _grouping_matrix(obs_ids)
        if Gw != Gb
            push!(Gs, Gw)
            push!(comp_kinds, :within)
        end
    elseif n_clusters < k
        push!(Gs, Matrix{Float64}(LinearAlgebra.I, k, k))
        push!(comp_kinds, :within)
    end

    # 3. Optional phylogenetic component
    if phylo_corr !== nothing
        Gp = _build_phylo_matrix(phylo_corr, k, species, species_labels)
        push!(Gs, Gp)
        push!(comp_kinds, :phylo)
    end

    is_reml = method === :REML
    th, loglik = _optimize_mv_components(yv, vv, Xm, Gs, is_reml)

    s2_b = 0.0
    s2_w = 0.0
    s2_p = 0.0
    for (r, kind) in enumerate(comp_kinds)
        if kind === :between
            s2_b = th[r]
        elseif kind === :within
            s2_w = th[r]
        elseif kind === :phylo
            s2_p = th[r]
        end
    end

    # Assemble fitted V and GLS estimates
    V = Matrix{Float64}(LinearAlgebra.Diagonal(vv))
    for r in eachindex(Gs)
        if th[r] > 0.0
            V .+= th[r] .* Gs[r]
        end
    end
    F = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(V))
    VinvX = F \ Xm
    Fx = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(Xm' * VinvX))
    vcov = Matrix{Float64}(inv(Fx))
    beta = Fx \ (VinvX' * yv)
    se_beta = Float64[sqrt(max(0.0, vcov[j, j])) for j in 1:p]
    zval = Float64[se_beta[j] > 0.0 ? beta[j] / se_beta[j] : 0.0 for j in 1:p]
    norm_d = Distributions.Normal()
    crit = Distributions.quantile(norm_d, 1.0 - 0.5 * (1.0 - lvl))
    pval = Float64[2.0 * Distributions.ccdf(norm_d, abs(zval[j])) for j in 1:p]
    ci_l = Float64[beta[j] - crit * se_beta[j] for j in 1:p]
    ci_u = Float64[beta[j] + crit * se_beta[j] for j in 1:p]

    # Nakagawa & Santos (2012) partitioned heterogeneity
    w0 = Float64[1.0 / vv[i] for i in 1:k]
    sw0 = sum(w0)
    sw0_2 = sum(abs2, w0)
    denom_typ = sw0^2 - sw0_2
    typical_v = denom_typ > 0.0 ? ((k - 1) * sw0) / denom_typ : 0.0
    tau2_total = s2_b + s2_w + s2_p
    v_total = tau2_total + typical_v
    if v_total > 0.0
        I2_b = s2_b / v_total
        I2_w = s2_w / v_total
        I2_p = s2_p / v_total
        I2_tot = tau2_total / v_total
    else
        I2_b = 0.0
        I2_w = 0.0
        I2_p = 0.0
        I2_tot = 0.0
    end
    H2_phylo = tau2_total > 0.0 ? s2_p / tau2_total : 0.0

    return MultilevelMetaResult(
        method, lvl, k, p, n_clusters,
        yv, vv, cl_str, labels, Xm, mnames,
        beta[1], se_beta[1], beta, se_beta, vcov, ci_l, ci_u, zval, pval,
        s2_b, s2_w, s2_p, tau2_total, typical_v,
        I2_tot, I2_b, I2_w, I2_p, H2_phylo, V, loglik
    )
end

function prediction_interval(
        res::MultilevelMetaResult;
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
    se_pred = sqrt(res.se^2 + res.tau2_total)
    alpha = 1.0 - lvl
    df = if method === :hts
        res.k >= 3 ? Float64(res.k - 2) : Inf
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

# ==============================================================================
# 3. Pustejovsky & Tipton (2018) / clubSandwich CR2 Cluster-Robust Variance
# ==============================================================================

"""
    ClusterRobustResult

Bias-reduced linearization (`CR2`) cluster-robust variance-covariance estimate with
Bell–McCaffrey / Pustejovsky–Tipton Satterthwaite degrees of freedom, returned by
[`robust_variance_cr2`](@ref) (parity with CRAN `clubSandwich::vcovCR(..., type = "CR2")`
and `clubSandwich::coef_test(..., test = "Satterthwaite")`).

# Fields
- `n_clusters::Int`: number of distinct clusters.
- `level::Float64`: nominal confidence level.
- `coef_names::Vector{String}`: coefficient labels.
- `beta::Vector{Float64}`: point estimates from the working meta-analysis model.
- `se::Vector{Float64}`: CR2 cluster-robust standard errors.
- `vcov::Matrix{Float64}`: CR2 variance-covariance matrix.
- `df::Vector{Float64}`: Satterthwaite effective degrees of freedom per coefficient.
- `tval::Vector{Float64}`, `pval::Vector{Float64}`: small-sample `t` statistics and
  two-sided p-values using Satterthwaite `df`.
- `ci_lower::Vector{Float64}`, `ci_upper::Vector{Float64}`: small-sample confidence
  intervals.
"""
struct ClusterRobustResult
    n_clusters::Int
    level::Float64
    coef_names::Vector{String}
    beta::Vector{Float64}
    se::Vector{Float64}
    vcov::Matrix{Float64}
    df::Vector{Float64}
    tval::Vector{Float64}
    pval::Vector{Float64}
    ci_lower::Vector{Float64}
    ci_upper::Vector{Float64}
end

function Base.show(io::IO, r::ClusterRobustResult)
    print(
        io, "ClusterRobustResult(CR2, clusters=", r.n_clusters,
        ", beta[1]=", round(r.beta[1]; sigdigits = 4),
        " ± ", round(r.se[1]; sigdigits = 4),
        ", df_Satt=", round(r.df[1]; digits = 2),
        ", p=", round(r.pval[1]; sigdigits = 3), ")"
    )
    return nothing
end

function _sym_mat_pow(M::Matrix{Float64}, power::Float64; tol::Float64 = 1.0e-12)::Matrix{Float64}
    eg = LinearAlgebra.eigen(LinearAlgebra.Symmetric(0.5 .* (M .+ M')))
    n = length(eg.values)
    d = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        ev = eg.values[i]
        if power < 0.0
            d[i] = ev > tol ? ev^power : 0.0
        else
            d[i] = ev > 0.0 ? ev^power : 0.0
        end
    end
    return eg.vectors * LinearAlgebra.Diagonal(d) * eg.vectors'
end

function _compute_cr2(
        yi::Vector{Float64},
        X::Matrix{Float64},
        Phi::Matrix{Float64},
        coef_names::Vector{String},
        clusters::AbstractVector,
        level::Float64
    )::ClusterRobustResult
    k, p = size(X)
    length(clusters) == k ||
        throw(
        MetaAnalysisValidationError(
            "clusters length ($(length(clusters))) must equal number of observations ($k)"
        )
    )
    cl_str = String[string(c) for c in clusters]
    uniq_cl = unique(cl_str)
    m = length(uniq_cl)
    m >= 2 ||
        throw(
        MetaAnalysisValidationError(
            "robust_variance_cr2 requires at least 2 clusters, got $m"
        )
    )

    F_phi = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(Phi))
    W = Matrix{Float64}(inv(F_phi))
    WX = W * X
    M = Matrix{Float64}(inv(LinearAlgebra.cholesky(LinearAlgebra.Symmetric(X' * WX))))
    beta = M * (WX' * yi)
    e = yi - X * beta
    H = X * M * WX'
    IH = Matrix{Float64}(LinearAlgebra.I, k, k) - H

    # Cluster indices and CR2 adjustment matrices A_j = D_j (D_j U_jj D_j)^{+1/2} D_j
    # (Pustejovsky & Tipton 2018, JBES 36:672-683, Eq. 7)
    idx_list = Vector{Vector{Int}}(undef, m)
    Aj_list = Vector{Matrix{Float64}}(undef, m)
    Wj_list = Vector{Matrix{Float64}}(undef, m)
    Xj_list = Vector{Matrix{Float64}}(undef, m)

    meat = zeros(Float64, p, p)
    for j in 1:m
        idx = findall(==(uniq_cl[j]), cl_str)
        idx_list[j] = idx
        Phij = Phi[idx, idx]
        # Working block inverse weight matching clubSandwich working model
        Wj = Matrix{Float64}(inv(LinearAlgebra.cholesky(LinearAlgebra.Symmetric(Phij))))
        Xj = X[idx, :]
        ej = e[idx]
        IH_j = IH[idx, :]
        Ujj = IH_j * Phi * IH_j'
        Dj = _sym_mat_pow(Phij, 0.5)
        Sjj = Dj * Ujj * Dj
        Aj = Dj * _sym_mat_pow(Sjj, -0.5) * Dj

        Aj_list[j] = Aj
        Wj_list[j] = Wj
        Xj_list[j] = Xj
        score_j = Xj' * Wj * Aj * ej
        meat .+= score_j * score_j'
    end

    V_cr2 = M * meat * M
    V_cr2 = 0.5 .* (V_cr2 .+ V_cr2')
    se = Float64[sqrt(max(0.0, V_cr2[q, q])) for q in 1:p]

    # Exact Bell-McCaffrey / Pustejovsky-Tipton Satterthwaite degrees of freedom per contrast
    df = Vector{Float64}(undef, p)
    tval = Vector{Float64}(undef, p)
    pval = Vector{Float64}(undef, p)
    ci_l = Vector{Float64}(undef, p)
    ci_u = Vector{Float64}(undef, p)
    alpha = 1.0 - level

    G_vecs = Matrix{Float64}(undef, k, m)
    for q in 1:p
        l_col = M[:, q]
        for j in 1:m
            idx = idx_list[j]
            IH_j = IH[idx, :]
            # g_j = (I - H)' S_j' A_j' W_j X_j M e_q
            v_j = Aj_list[j]' * Wj_list[j] * (Xj_list[j] * l_col)
            G_vecs[:, j] = IH_j' * v_j
        end
        Gmat = G_vecs' * Phi * G_vecs
        tr_g = LinearAlgebra.tr(Gmat)
        tr_g2 = sum(abs2, Gmat)
        df_q = tr_g2 > 0.0 ? (tr_g^2) / tr_g2 : 1.0
        df[q] = df_q
        tq = se[q] > 0.0 ? beta[q] / se[q] : 0.0
        tval[q] = tq
        dist_q = Distributions.TDist(max(df_q, 1.0e-6))
        pval[q] = 2.0 * Distributions.ccdf(dist_q, abs(tq))
        crit_q = Distributions.quantile(dist_q, 1.0 - 0.5 * alpha)
        ci_l[q] = beta[q] - crit_q * se[q]
        ci_u[q] = beta[q] + crit_q * se[q]
    end

    return ClusterRobustResult(
        m, level, coef_names, beta, se, V_cr2, df, tval, pval, ci_l, ci_u
    )
end

"""
    robust_variance_cr2(res::MetaAnalysisResult, clusters; level = res.level) -> ClusterRobustResult
    robust_variance_cr2(res::MetaRegressionResult, clusters; level = res.level) -> ClusterRobustResult
    robust_variance_cr2(res::MultilevelMetaResult, clusters = res.clusters; level = res.level) -> ClusterRobustResult

Compute Pustejovsky & Tipton (2018) / `clubSandwich` CR2 bias-reduced linearization
cluster-robust variance estimates and Bell–McCaffrey Satterthwaite degrees of freedom for
any fitted meta-analysis, meta-regression, or multilevel/phylogenetic meta-analysis model.
"""
function robust_variance_cr2(
        res::MetaAnalysisResult,
        clusters::AbstractVector;
        level::Real = res.level
    )::ClusterRobustResult
    lvl = _validate_level(level)
    X = ones(Float64, res.k, 1)
    Phi = Matrix{Float64}(LinearAlgebra.Diagonal(res.vi .+ res.tau2))
    return _compute_cr2(res.yi, X, Phi, String["intercept"], clusters, lvl)
end

function robust_variance_cr2(
        res::MetaRegressionResult,
        clusters::AbstractVector;
        level::Real = res.level
    )::ClusterRobustResult
    lvl = _validate_level(level)
    Phi = Matrix{Float64}(LinearAlgebra.Diagonal(res.vi .+ res.tau2))
    return _compute_cr2(res.yi, res.X, Phi, copy(res.moderator_names), clusters, lvl)
end

function robust_variance_cr2(
        res::MultilevelMetaResult,
        clusters::AbstractVector = res.clusters;
        level::Real = res.level
    )::ClusterRobustResult
    lvl = _validate_level(level)
    return _compute_cr2(res.yi, res.X, res.V, copy(res.moderator_names), clusters, lvl)
end
