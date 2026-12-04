"""
    EcologicalMetaAnalysis

Pure-MIT, Catlab-free Julia 1.13 package for ecological meta-analysis, multilevel and
phylogenetic evidence synthesis, publication-bias and replication diagnostics, and
decision-analytic uncertainty propagation across the `ecorecipes` ecosystem.

Provides:
- **Ecological effect-size calculator** (parity with CRAN `metafor::escalc`):
  [`EffectSizeTable`](@ref), [`VALID_EFFECT_MEASURES`](@ref), [`escalc`](@ref)
  (`:lnRR`, `:lnRR_lajeunesse`, `:hedges_g`, `:cohens_d`, `:fishers_z`, `:log_or`,
  `:log_rr`, `:raw_mean`, `:raw_diff`, `:logit_prop`), [`z_to_r`](@ref),
  [`GearyCheckResult`](@ref), and [`geary_check`](@ref).
- **Fixed- and random-effects univariate synthesis** (parity with CRAN `metafor::rma.uni`,
  `meta::metagen`, and Python `statsmodels.stats.meta_analysis.combine_effects`):
  [`VALID_META_METHODS`](@ref), [`MetaAnalysisResult`](@ref), [`fit_meta_analysis`](@ref)
  (`:FE`, `:DL`, `:REML`, `:ML`, `:PM`, `:SJ`, `:HE`, optional `hksj = true`, Viechtbauer
  Q-profile `tau2_ci`), [`PredictionInterval`](@ref), [`prediction_interval`](@ref),
  [`LeaveOneOutResult`](@ref), [`leave_one_out`](@ref), [`InfluenceDiagnostics`](@ref),
  and [`influence_diagnostics`](@ref).
- **Meta-regression, multilevel/phylogenetic REML, and CR2 cluster-robust inference**
  (parity with CRAN `metafor::rma(mods=...)`, `metafor::rma.mv`, and `clubSandwich`):
  [`MetaRegressionResult`](@ref), [`fit_meta_regression`](@ref),
  [`MultilevelMetaResult`](@ref), [`fit_multilevel_meta`](@ref) (with Nakagawa & Santos
  2012 partitioned `I2`), [`ClusterRobustResult`](@ref), and [`robust_variance_cr2`](@ref).
- **Cross-taxon proxy transfer bias, publication bias, and replication triage** (parity
  with CRAN `metafor::regtest`/`ranktest`/`trimfill`/`fsn`/`selmodel` and `weightr`):
  [`ProxyTransferModel`](@ref), [`apply_proxy_transfer`](@ref), [`EggerTestResult`](@ref),
  [`egger_test`](@ref), [`BeggRankTestResult`](@ref), [`begg_rank_test`](@ref),
  [`TrimAndFillResult`](@ref), [`trim_and_fill`](@ref), [`PetPeeseResult`](@ref),
  [`pet_peese`](@ref), [`SelectionModelResult`](@ref), [`selection_model`](@ref),
  [`FailsafeNResult`](@ref), [`failsafe_n`](@ref), [`ioannidis_ppv`](@ref),
  [`WinnersCurseResult`](@ref), [`winners_curse_shrinkage`](@ref),
  [`ReplicationPowerResult`](@ref), and [`replication_power`](@ref).
- **Provenance and weak-dependency ecosystem bridges**: [`to_literature_parameter`](@ref)
  (`ModelProvenance.jl`), `EcologicalInterfaces.parameter_draws` / `draw_weights`, plus
  weak-dependency extensions for `DecisionAnalysis.jl` ([`predictive_sample_belief`](@ref),
  [`transfer_credal_set`](@ref), [`site_calibration_study`](@ref)),
  `ExpertElicitation.jl` ([`to_mc_node`](@ref)), and `ResilienceCore.jl`
  ([`meta_derivation_event`](@ref)).
"""
module EcologicalMetaAnalysis

using Distributions: Distributions
using EcologicalInterfaces: EcologicalInterfaces, draw_weights, parameter_draws
using LinearAlgebra: LinearAlgebra
using ModelProvenance: ModelProvenance, LiteratureParameter
using Optim: Optim
using Random: Random, AbstractRNG, Xoshiro
using SpecialFunctions: SpecialFunctions
using Statistics: Statistics
using Tables: Tables

# Exceptions
export EcologicalMetaAnalysisError, MetaAnalysisValidationError, MissingMetaExtensionError

# Effect-size engine & Geary diagnostic
export VALID_EFFECT_MEASURES, EffectSizeTable, GearyCheckResult
export escalc, z_to_r, geary_check

# Fixed- and random-effects univariate meta-analysis & diagnostics
export VALID_META_METHODS, MetaAnalysisResult, PredictionInterval,
    LeaveOneOutResult, InfluenceDiagnostics
export fit_meta_analysis, prediction_interval, leave_one_out, influence_diagnostics

# Meta-regression, multilevel/phylogenetic meta-analysis & CR2 cluster-robust variance
export MetaRegressionResult, MultilevelMetaResult, ClusterRobustResult
export fit_meta_regression, fit_multilevel_meta, robust_variance_cr2

# Proxy transfer bias, publication bias & replication triage
export ProxyTransferModel, EggerTestResult, BeggRankTestResult, TrimAndFillResult,
    PetPeeseResult, SelectionModelResult, FailsafeNResult,
    WinnersCurseResult, ReplicationPowerResult
export apply_proxy_transfer, egger_test, begg_rank_test, trim_and_fill, pet_peese,
    selection_model, failsafe_n, ioannidis_ppv, winners_curse_shrinkage, replication_power

# ModelProvenance bridge & weak-dependency extension entry points
export to_literature_parameter
export predictive_sample_belief, transfer_credal_set, site_calibration_study,
    to_mc_node, meta_derivation_event

include("errors.jl")
include("effect_sizes.jl")
include("random_effects.jl")
include("multilevel.jl")
include("bias_and_transfer.jl")
include("interfaces.jl")

end # module EcologicalMetaAnalysis
