# EcologicalMetaAnalysis.jl

Pure-MIT, Catlab-free Julia 1.13 package for ecological meta-analysis, multilevel and
phylogenetic evidence synthesis, publication-bias and replication diagnostics, and
decision-analytic uncertainty propagation across the `ecorecipes` ecosystem.

## Core Capabilities

1. **Ecological Effect-Size Engine (`escalc`, `geary_check`, `z_to_r`)**:
   - Ten canonical effect-size measures (`:lnRR`, `:lnRR_lajeunesse`, `:hedges_g` with exact
     $J(df)$ and unbiased or large-sample variance, `:cohens_d`, `:fishers_z`, `:log_or`,
     `:log_rr`, `:raw_mean`, `:raw_diff`, `:logit_prop`) in a `Tables.jl`-compatible
     [`EffectSizeTable`](@ref) with machine-precision parity against CRAN `metafor::escalc`.
   - Geary's small-sample normality check ([`geary_check`](@ref)) following Hedges et al.
     (1999) and Lajeunesse (2015).
2. **Fixed- & Random-Effects Synthesis (`fit_meta_analysis`, `prediction_interval`)**:
   - Seven canonical heterogeneity estimators (`:FE`, `:DL`, `:REML`, `:ML`, `:PM`, `:SJ`,
     `:HE`), Hartung–Knapp–Sidik–Jonkman (`hksj = true`) small-sample inference, and
     Viechtbauer's (2007) exact Q-profile confidence interval for $\tau^2$.
   - Site-level prediction intervals ([`prediction_interval`](@ref)) supporting both
     Higgins–Thompson–Spiegelhalter ($t_{k-2}$) and `metafor::predict.rma` conventions.
   - Leave-one-out sensitivity ([`leave_one_out`](@ref)) and Viechtbauer–Cheung (2010)
     influence / Baujat diagnostics ([`influence_diagnostics`](@ref)).
3. **Meta-Regression, Multilevel/Phylogenetic REML & CR2 Robust Variance**:
   - Mixed-effects meta-regression ([`fit_meta_regression`](@ref)) with omnibus $Q_M$,
     residual $Q_E$, pseudo-$R^2$, and HKSJ.
   - Three-level and phylogenetic REML/ML synthesis ([`fit_multilevel_meta`](@ref)) with
     Nakagawa & Santos (2012) partitioned heterogeneity (`I2_total`, `I2_between`,
     `I2_within`, `I2_phylo`, and `H2_phylo`).
   - Pustejovsky & Tipton (2018) / `clubSandwich` CR2 bias-reduced linearization and
     Satterthwaite degrees of freedom ([`robust_variance_cr2`](@ref)).
4. **Proxy Transfer Bias, Publication Bias & Replication Triage**:
   - Directional cross-taxon transfer models ([`apply_proxy_transfer`](@ref),
     [`ProxyTransferModel`](@ref)).
   - Publication bias diagnostics: [`egger_test`](@ref), [`begg_rank_test`](@ref) (exact
     Harding 1984 permutation p-values), [`trim_and_fill`](@ref) (`:L0` and `:R0`),
     [`pet_peese`](@ref), Vevea–Hedges step weight-function [`selection_model`](@ref), and
     [`failsafe_n`](@ref) (`:rosenthal` and `:orwin`).
   - Meta-research triage: [`ioannidis_ppv`](@ref), [`winners_curse_shrinkage`](@ref), and
     [`replication_power`](@ref).
5. **Ecosystem Provenance & Weak-Dependency Bridges**:
   - [`to_literature_parameter`](@ref) exporting site-level predictive intervals (`:meta_analysis`)
     or bias-expanded envelopes (`:proxy_taxon`) to `ModelProvenance.LiteratureParameter`.
   - `EcologicalInterfaces.parameter_draws` and `draw_weights`.
   - Optional extensions for `DecisionAnalysis.jl` ([`predictive_sample_belief`](@ref),
     [`transfer_credal_set`](@ref), [`site_calibration_study`](@ref)),
     `ExpertElicitation.jl` ([`to_mc_node`](@ref)), and `ResilienceCore.jl`
     ([`meta_derivation_event`](@ref)).
