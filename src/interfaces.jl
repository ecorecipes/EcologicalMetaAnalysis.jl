# ModelProvenance bridge, EcologicalInterfaces parameter-draw adapters, and
# zero-overwrite weak-dependency extension stubs (Base.get_extension).

# ==============================================================================
# 1. ModelProvenance Bridge: to_literature_parameter
# ==============================================================================

function _normalize_cites(citation_keys::AbstractString)::Vector{String}
    return String[String(citation_keys)]
end
function _normalize_cites(citation_keys::AbstractVector{<:AbstractString})::Vector{String}
    return String[String(c) for c in citation_keys]
end

"""
    to_literature_parameter(res::Union{MetaAnalysisResult, MultilevelMetaResult},
                            name, label, units, citation_keys, source_system;
                            use_prediction_interval = true, level = 0.95,
                            pi_method = :hts, grade = :meta_analysis,
                            uncertainty_axis = nothing, notes = "",
                            transfer_bias_note = "") -> ModelProvenance.LiteratureParameter
    to_literature_parameter(ptm::ProxyTransferModel,
                            name, label, units, citation_keys, source_system;
                            grade = :proxy_taxon, uncertainty_axis = :mixed,
                            notes = "", transfer_bias_note = "") -> ModelProvenance.LiteratureParameter

Convert a fitted meta-analysis or cross-taxon [`ProxyTransferModel`](@ref) directly into
a machine-auditable `ModelProvenance.LiteratureParameter`.

- When `use_prediction_interval = true` (default), the parameter interval `[lower, upper]`
  is the **site-level prediction interval** (`prediction_interval(res; level, method = pi_method)`),
  propagating both estimation error `SE` and between-site heterogeneity `tau2` rather than
  only the narrow grand-mean confidence interval.
- For [`ProxyTransferModel`](@ref), sets `grade = :proxy_taxon` by default, records the
  bias-expanded envelope `[ptm.interval_lower, ptm.interval_upper]`, and populates
  `transfer_bias_note` with source/target taxon, shift bounds, and variance inflation.
"""
function to_literature_parameter(
        res::Union{MetaAnalysisResult, MultilevelMetaResult},
        name::Union{Symbol, AbstractString},
        label::AbstractString,
        units::AbstractString,
        citation_keys::Union{AbstractString, AbstractVector{<:AbstractString}},
        source_system::AbstractString;
        use_prediction_interval::Bool = true,
        level::Real = 0.95,
        pi_method::Symbol = :hts,
        grade::Symbol = :meta_analysis,
        uncertainty_axis::Union{Nothing, Symbol} = nothing,
        notes::AbstractString = "",
        transfer_bias_note::AbstractString = ""
    )::ModelProvenance.LiteratureParameter
    cites::Vector{String} = _normalize_cites(citation_keys)
    tau2_eff = res isa MetaAnalysisResult ? res.tau2 : res.tau2_total
    i2_eff = res isa MetaAnalysisResult ? res.I2 : res.I2_total
    lo, hi, iv_desc = if use_prediction_interval
        pi_res = prediction_interval(res; level, method = pi_method)
        pi_res.lower, pi_res.upper,
            string(round(100.0 * pi_res.level; digits = 1), "% site-level PI (:", pi_method, ")")
    else
        c_lo = res isa MetaAnalysisResult ? res.ci_lower : res.ci_lower[1]
        c_hi = res isa MetaAnalysisResult ? res.ci_upper : res.ci_upper[1]
        c_lo, c_hi, string(round(100.0 * res.level; digits = 1), "% grand-mean CI")
    end
    ax::Symbol = uncertainty_axis === nothing ? (tau2_eff > 0.0 ? :mixed : :epistemic) :
        uncertainty_axis
    auto_note = string(
        "Meta-analysis (method=:", res.method, ", k=", res.k,
        ", mu=", round(res.mu; sigdigits = 4), ", se=", round(res.se; sigdigits = 4),
        ", tau2=", round(tau2_eff; sigdigits = 4), ", I2=", round(100.0 * i2_eff; digits = 1),
        "%; bounds = ", iv_desc, ")"
    )
    notes_s = String(notes)
    full_note::String = isempty(notes_s) ? auto_note : string(auto_note, "; ", notes_s)
    return ModelProvenance.LiteratureParameter(
        Symbol(name),
        String(label),
        res.mu,
        lo,
        hi,
        String(units),
        grade,
        cites,
        String(source_system),
        full_note;
        uncertainty_axis = ax,
        transfer_bias_note = String(transfer_bias_note)
    )
end

function to_literature_parameter(
        ptm::ProxyTransferModel,
        name::Union{Symbol, AbstractString},
        label::AbstractString,
        units::AbstractString,
        citation_keys::Union{AbstractString, AbstractVector{<:AbstractString}},
        source_system::AbstractString;
        grade::Symbol = :proxy_taxon,
        uncertainty_axis::Symbol = :mixed,
        notes::AbstractString = "",
        transfer_bias_note::AbstractString = ""
    )::ModelProvenance.LiteratureParameter
    cites::Vector{String} = _normalize_cites(citation_keys)
    mid_val = clamp(
        ptm.mu + 0.5 * (ptm.shift_lower + ptm.shift_upper),
        ptm.interval_lower,
        ptm.interval_upper
    )
    src = isempty(ptm.source_taxon) ? String(source_system) : ptm.source_taxon
    tgt = isempty(ptm.target_taxon) ? "focal target" : ptm.target_taxon
    auto_bias = string(
        "Proxy transfer ", src, " -> ", tgt,
        ": shift∈[", round(ptm.shift_lower; sigdigits = 4), ", ",
        round(ptm.shift_upper; sigdigits = 4), "], variance_inflation=",
        round(ptm.variance_inflation; sigdigits = 4)
    )
    tb_s = String(transfer_bias_note)
    full_bias::String = isempty(tb_s) ? auto_bias : string(auto_bias, "; ", tb_s)
    auto_note = string(
        "Proxy-transferred meta-analysis (k=", ptm.k, ", source mu=",
        round(ptm.mu; sigdigits = 4), ", pred_sd=", round(ptm.predictive_sd; sigdigits = 4),
        ", ", round(100.0 * ptm.level; digits = 1), "% bias-expanded envelope)"
    )
    if !isempty(ptm.notes)
        auto_note = string(auto_note, "; ", ptm.notes)
    end
    notes_s = String(notes)
    full_note::String = isempty(notes_s) ? auto_note : string(auto_note, "; ", notes_s)
    return ModelProvenance.LiteratureParameter(
        Symbol(name),
        String(label),
        mid_val,
        ptm.interval_lower,
        ptm.interval_upper,
        String(units),
        grade,
        cites,
        String(source_system),
        full_note;
        uncertainty_axis,
        transfer_bias_note = full_bias
    )
end

# ==============================================================================
# 2. EcologicalInterfaces Parameter-Draw & Weight Adapters
# ==============================================================================

function _predictive_draw_vector(
        res::Union{MetaAnalysisResult, MultilevelMetaResult},
        n_draws::Int,
        rng::Random.AbstractRNG
    )::Vector{Float64}
    tau2_eff = res isa MetaAnalysisResult ? res.tau2 : res.tau2_total
    sd_pred = sqrt(res.se^2 + tau2_eff)
    return Float64[res.mu + sd_pred * randn(rng) for _ in 1:n_draws]
end

function _predictive_draw_vector(
        ptm::ProxyTransferModel,
        n_draws::Int,
        rng::Random.AbstractRNG
    )::Vector{Float64}
    span = ptm.shift_upper - ptm.shift_lower
    return Float64[
        (ptm.mu + ptm.shift_lower + span * rand(rng)) + ptm.predictive_sd * randn(rng)
            for _ in 1:n_draws
    ]
end

function EcologicalInterfaces.draw_weights(
        ::Union{MetaAnalysisResult, MultilevelMetaResult, ProxyTransferModel};
        n_draws::Integer = 1000
    )
    nd = Int(n_draws)
    nd >= 1 || throw(MetaAnalysisValidationError("n_draws must be >= 1, got $n_draws"))
    return fill(1.0 / nd, nd)
end

function EcologicalInterfaces.parameter_draws(
        src::Union{MetaAnalysisResult, MultilevelMetaResult, ProxyTransferModel};
        n_draws::Integer = 1000,
        parameter::Union{Symbol, AbstractString} = :effect,
        rng::Random.AbstractRNG = Random.Xoshiro(1)
    )
    nd = Int(n_draws)
    nd >= 1 || throw(MetaAnalysisValidationError("n_draws must be >= 1, got $n_draws"))
    vals = _predictive_draw_vector(src, nd, rng)
    return NamedTuple{(Symbol(parameter),)}((vals,))
end

# ==============================================================================
# 3. Zero-Overwrite Weak-Dependency Extension Stubs (`Base.get_extension`)
# ==============================================================================

"""
    predictive_sample_belief(res, param_name = :effect; n_draws = 1000,
                             rng = Random.Xoshiro(1)) -> DecisionAnalysis.SampleBelief

Construct a `DecisionAnalysis.SampleBelief` by drawing `n_draws` samples from the
**site-level predictive distribution** `Normal(mu, sqrt(se^2 + tau2))` (NOT the narrow
grand-mean confidence interval `Normal(mu, se)`).

For [`MultilevelMetaResult`](@ref), uses `tau2_total = sigma2_between + sigma2_within + sigma2_phylo`.
For [`ProxyTransferModel`](@ref), draws shift uncertainty uniformly across
`[shift_lower, shift_upper]` and adds inflated site-level predictive variability
`Normal(0, predictive_sd)`.

Requires `using DecisionAnalysis` (extension `EcologicalMetaAnalysisDecisionAnalysisExt`).
"""
function predictive_sample_belief(args...; kwargs...)
    ext = Base.get_extension(EcologicalMetaAnalysis, :EcologicalMetaAnalysisDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingMetaExtensionError(:predictive_sample_belief, :DecisionAnalysis))
    return ext._predictive_sample_belief(args...; kwargs...)
end

"""
    transfer_credal_set(ptm::ProxyTransferModel, thresholds_or_bins;
                        state_labels = nothing, n_grid = 5) -> DecisionAnalysis.CredalSet

Discretize a bias-expanded [`ProxyTransferModel`](@ref) over `thresholds_or_bins` into a
`DecisionAnalysis.CredalSet` whose extreme points sweep the directional transfer shift
interval `[ptm.predictive_mean_lower, ptm.predictive_mean_upper]` (and variance inflation
range when `ptm.variance_inflation > 1`), enabling Γ-maximin, E-admissibility, and robust
EVPI analysis under cross-taxon transfer ambiguity.

Requires `using DecisionAnalysis` (extension `EcologicalMetaAnalysisDecisionAnalysisExt`).
"""
function transfer_credal_set(args...; kwargs...)
    ext = Base.get_extension(EcologicalMetaAnalysis, :EcologicalMetaAnalysisDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingMetaExtensionError(:transfer_credal_set, :DecisionAnalysis))
    return ext._transfer_credal_set(args...; kwargs...)
end

"""
    site_calibration_study(res; param_name = :effect, site_sd = nothing,
                           n_obs = 10, cost = 0.0) -> DecisionAnalysis.NormalStudy
    site_calibration_study(res, param_name; site_sd = nothing,
                           n_obs = 10, cost = 0.0) -> DecisionAnalysis.NormalStudy

Build a `DecisionAnalysis.NormalStudy` representing a local site-calibration field study
of `n_obs` observations with per-observation measurement SD `site_sd` (defaulting to the
median within-study SD `sqrt(median(res.vi))` when omitted), suitable for site-calibration
EVSI and ENBS evaluation via `DecisionAnalysis.evsi` and `DecisionAnalysis.enbs(est; cost)`.

Requires `using DecisionAnalysis` (extension `EcologicalMetaAnalysisDecisionAnalysisExt`).
"""
function site_calibration_study(args...; kwargs...)
    ext = Base.get_extension(EcologicalMetaAnalysis, :EcologicalMetaAnalysisDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingMetaExtensionError(:site_calibration_study, :DecisionAnalysis))
    return ext._site_calibration_study(args...; kwargs...)
end

"""
    to_mc_node(res; nsv = 100, nsu = 100, rng = Random.Xoshiro(1)) -> ExpertElicitation.MCNode{Float64}

Convert a [`MetaAnalysisResult`](@ref), [`MultilevelMetaResult`](@ref), or
[`ProxyTransferModel`](@ref) into a two-dimensional (second-order) Monte Carlo `:VU`
`ExpertElicitation.MCNode` cleanly decoupling:

- **Epistemic parameter uncertainty (`U`, dimension 2, size `nsu`)**: grand-mean estimation
  uncertainty `u_j ~ Normal(mu, se)` (plus transfer shift ambiguity for
  [`ProxyTransferModel`](@ref)).
- **Between-site aleatory variability (`V`, dimension 1, size `nsv`)**: site-level
  heterogeneity `v_{i,j} ~ Normal(0, tau)` around each epistemic realization `u_j`.

Requires `using ExpertElicitation` (extension `EcologicalMetaAnalysisExpertElicitationExt`).
"""
function to_mc_node(args...; kwargs...)
    ext = Base.get_extension(EcologicalMetaAnalysis, :EcologicalMetaAnalysisExpertElicitationExt)
    ext === nothing &&
        throw(MissingMetaExtensionError(:to_mc_node, :ExpertElicitation))
    return ext._to_mc_node(args...; kwargs...)
end

"""
    meta_derivation_event(res, target::Symbol; inputs = Symbol[],
                          note = "") -> ResilienceCore.DerivationEvent

Create an immutable `:parameterize` `ResilienceCore.DerivationEvent` recording the
meta-analytic synthesis (or [`ProxyTransferModel`](@ref)) provenance, heterogeneity
witnesses (`tau2`, `I2`, `Q`, prediction interval), and verification tier
(`:checked_runtime` for meta-analyses, `:heuristic` for proxy transfers).

Requires `using ResilienceCore` (extension `EcologicalMetaAnalysisResilienceCoreExt`).
"""
function meta_derivation_event(args...; kwargs...)
    ext = Base.get_extension(EcologicalMetaAnalysis, :EcologicalMetaAnalysisResilienceCoreExt)
    ext === nothing &&
        throw(MissingMetaExtensionError(:meta_derivation_event, :ResilienceCore))
    return ext._meta_derivation_event(args...; kwargs...)
end
