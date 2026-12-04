module EcologicalMetaAnalysisResilienceCoreExt

using EcologicalMetaAnalysis: EcologicalMetaAnalysis, MetaAnalysisResult,
    MultilevelMetaResult, ProxyTransferModel, prediction_interval
using ResilienceCore: ResilienceCore, DerivationEvent

function _meta_derivation_event(
        res::MetaAnalysisResult,
        target::Union{Symbol, AbstractString};
        inputs::AbstractVector{Symbol} = Symbol[],
        note::AbstractString = ""
    )::DerivationEvent
    pi_res = prediction_interval(res; level = res.level)
    witness = Dict{Symbol, Any}(
        :record_type => :meta_analysis,
        :method => res.method,
        :hksj => res.hksj,
        :k => res.k,
        :mu => res.mu,
        :se => res.se,
        :ci => (res.ci_lower, res.ci_upper),
        :tau2 => res.tau2,
        :tau2_ci => res.tau2_ci,
        :I2 => res.I2,
        :H2 => res.H2,
        :Q => res.Q,
        :Q_pval => res.Q_pval,
        :prediction_interval => (pi_res.lower, pi_res.upper),
    )
    auto_note = "Meta-analysis (method=:$(res.method), k=$(res.k), " *
        "mu=$(round(res.mu; sigdigits = 4)) ± $(round(res.se; sigdigits = 4)), " *
        "tau2=$(round(res.tau2; sigdigits = 4)), I2=$(round(100.0 * res.I2; digits = 1))%, " *
        "PI=[$(round(pi_res.lower; sigdigits = 4)), $(round(pi_res.upper; sigdigits = 4))])"
    full_note = isempty(note) ? auto_note : auto_note * "; " * String(note)
    in_syms = isempty(inputs) ? Symbol[Symbol(s) for s in res.study_labels] :
        Symbol[Symbol(s) for s in inputs]
    return DerivationEvent(
        :parameterize,
        Symbol(target);
        inputs = in_syms,
        witness = witness,
        verification = :checked_runtime,
        error_bound = pi_res.se_pred,
        note = full_note
    )
end

function _meta_derivation_event(
        res::MultilevelMetaResult,
        target::Union{Symbol, AbstractString};
        inputs::AbstractVector{Symbol} = Symbol[],
        note::AbstractString = ""
    )::DerivationEvent
    pi_res = prediction_interval(res; level = res.level)
    witness = Dict{Symbol, Any}(
        :record_type => :multilevel_meta_analysis,
        :method => res.method,
        :k => res.k,
        :n_clusters => res.n_clusters,
        :mu => res.mu,
        :se => res.se,
        :sigma2_between => res.sigma2_between,
        :sigma2_within => res.sigma2_within,
        :sigma2_phylo => res.sigma2_phylo,
        :I2_total => res.I2_total,
        :I2_between => res.I2_between,
        :I2_within => res.I2_within,
        :I2_phylo => res.I2_phylo,
        :H2_phylo => res.H2_phylo,
        :prediction_interval => (pi_res.lower, pi_res.upper),
    )
    auto_note = "Multilevel meta-analysis (method=:$(res.method), k=$(res.k), " *
        "clusters=$(res.n_clusters), mu=$(round(res.mu; sigdigits = 4)) ± $(round(res.se; sigdigits = 4)), " *
        "I2_total=$(round(100.0 * res.I2_total; digits = 1))%, " *
        "I2_phylo=$(round(100.0 * res.I2_phylo; digits = 1))%)"
    full_note = isempty(note) ? auto_note : auto_note * "; " * String(note)
    in_syms = isempty(inputs) ? Symbol[Symbol(s) for s in res.study_labels] :
        Symbol[Symbol(s) for s in inputs]
    return DerivationEvent(
        :parameterize,
        Symbol(target);
        inputs = in_syms,
        witness = witness,
        verification = :checked_runtime,
        error_bound = pi_res.se_pred,
        note = full_note
    )
end

function _meta_derivation_event(
        ptm::ProxyTransferModel,
        target::Union{Symbol, AbstractString};
        inputs::AbstractVector{Symbol} = Symbol[],
        note::AbstractString = ""
    )::DerivationEvent
    witness = Dict{Symbol, Any}(
        :record_type => :proxy_taxon_transfer,
        :source_taxon => ptm.source_taxon,
        :target_taxon => ptm.target_taxon,
        :mu => ptm.mu,
        :se => ptm.se,
        :tau2 => ptm.tau2,
        :shift_lower => ptm.shift_lower,
        :shift_upper => ptm.shift_upper,
        :variance_inflation => ptm.variance_inflation,
        :predictive_sd => ptm.predictive_sd,
        :envelope => (ptm.interval_lower, ptm.interval_upper),
    )
    auto_note = "Proxy transfer ($(ptm.source_taxon) -> $(ptm.target_taxon), " *
        "shift∈[$(round(ptm.shift_lower; sigdigits = 4)), $(round(ptm.shift_upper; sigdigits = 4))], " *
        "var_infl=$(round(ptm.variance_inflation; sigdigits = 4)), " *
        "envelope=[$(round(ptm.interval_lower; sigdigits = 4)), $(round(ptm.interval_upper; sigdigits = 4))])"
    full_note = isempty(note) ? auto_note : auto_note * "; " * String(note)
    in_syms = isempty(inputs) ?
        (isempty(ptm.source_taxon) ? Symbol[] : Symbol[Symbol(ptm.source_taxon)]) :
        Symbol[Symbol(s) for s in inputs]
    return DerivationEvent(
        :parameterize,
        Symbol(target);
        inputs = in_syms,
        witness = witness,
        verification = :heuristic,
        error_bound = ptm.predictive_sd,
        note = full_note
    )
end

end # module EcologicalMetaAnalysisResilienceCoreExt
