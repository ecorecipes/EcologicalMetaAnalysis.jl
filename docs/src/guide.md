# User Guide

## Workflow Architecture

`EcologicalMetaAnalysis.jl` separates ecological synthesis into five composable layers that
connect raw primary-study summaries directly to downstream decision analysis, second-order
Monte Carlo risk assessment, and auditable model provenance:

1. **Effect-Size Extraction**: Use [`escalc`](@ref) to convert arm means, standard
   deviations, sample sizes, correlations, or $2 \times 2$ counts into an
   [`EffectSizeTable`](@ref) (`Tables.jl`-compatible). For log response ratios, run
   [`geary_check`](@ref) to flag small-sample studies where Lajeunesse's (2015) bias
   correction (`:lnRR_lajeunesse`) is advisable.
2. **Univariate Pooling & Prediction Intervals**: Pass `EffectSizeTable` or `(yi, vi)` to
   [`fit_meta_analysis`](@ref) with any of the seven estimators in
   [`VALID_META_METHODS`](@ref) (`:FE`, `:DL`, `:REML`, `:ML`, `:PM`, `:SJ`, `:HE`) and
   optional `hksj = true`. Always distinguish the grand-mean confidence interval
   (`res.ci_lower`, `res.ci_upper`) from the site-level [`prediction_interval`](@ref),
   which propagates between-study heterogeneity ($\sqrt{\mathrm{SE}^2 + \hat{\tau}^2}$).
   Audit sensitivity with [`leave_one_out`](@ref) and [`influence_diagnostics`](@ref).
3. **Moderators, Non-Independence & Phylogeny**: Fit moderator regressions with
   [`fit_meta_regression`](@ref), account for clustered studies, repeated observations,
   and shared phylogenetic history with [`fit_multilevel_meta`](@ref) (returning
   Nakagawa & Santos 2012 partitioned heterogeneity), and protect fixed-effect inference
   against residual misspecification with [`robust_variance_cr2`](@ref) (Pustejovsky &
   Tipton 2018 CR2 with Bell–McCaffrey Satterthwaite degrees of freedom).
4. **Publication Bias, Replication Triage & Proxy Transfers**: Audit selective reporting via
   [`egger_test`](@ref), [`begg_rank_test`](@ref), [`trim_and_fill`](@ref),
   [`pet_peese`](@ref), Vevea–Hedges [`selection_model`](@ref), and [`failsafe_n`](@ref).
   Quantify discovery reliability via [`ioannidis_ppv`](@ref),
   [`winners_curse_shrinkage`](@ref), and [`replication_power`](@ref). When transferring
   estimates across taxa or systems, expand predictive uncertainty explicitly using
   [`apply_proxy_transfer`](@ref).
5. **Downstream Ecosystem Bridges**:
   - Call [`to_literature_parameter`](@ref) to emit a `ModelProvenance.LiteratureParameter`
     (`:meta_analysis` with site-level PI by default, or `:proxy_taxon` from a
     [`ProxyTransferModel`](@ref)).
   - Load `DecisionAnalysis` to access [`predictive_sample_belief`](@ref) (site-level
     predictive draws), [`transfer_credal_set`](@ref), and [`site_calibration_study`](@ref)
     (returning `DecisionAnalysis.NormalStudy` for site-calibration EVSI/ENBS).
   - Load `ExpertElicitation` to call [`to_mc_node`](@ref), cleanly separating between-site
     variability $V \sim \mathcal{N}(0, \hat{\tau}^2)$ from parameter estimation
     uncertainty $U \sim \mathcal{N}(\hat{\mu}, \mathrm{SE}^2)$.
   - Load `ResilienceCore` to emit auditable `:parameterize` records via
     [`meta_derivation_event`](@ref).

## Cross-Language Numerical Parity

All core numerical routines are verified live in `validation/parity_metafor_statsmodels.jl`
against CRAN R (`metafor`, `meta`, `metadat`, `clubSandwich`, `weightr`) and Python
(`statsmodels.stats.meta_analysis`, `scipy.stats`). Note that `EcologicalMetaAnalysis.jl`
reports heterogeneity proportions `I2` and meta-regression `R2` on the dimensionless `[0, 1]`
scale (matching Python `statsmodels` and equalling `metafor`'s percentage values divided by
`100`), and includes the Harville (1974) $\frac{1}{2}\log|X^\top X|$ constant in REML
log-likelihoods to match `metafor` and `lme4`.
