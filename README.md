# EcologicalMetaAnalysis.jl

Pure-MIT, Catlab-free Julia 1.13 package for ecological meta-analysis, multilevel and
phylogenetic evidence synthesis, publication-bias and replication diagnostics, and
decision-analytic uncertainty propagation across the `ecorecipes` ecosystem.

## Overview

`EcologicalMetaAnalysis.jl` assimilates canonical CRAN R (`metafor`, `meta`,
`clubSandwich`, `weightr`) and Python (`statsmodels.stats.meta_analysis`, `scipy.stats`)
meta-analytic methodology into a lightweight, type-stable Julia core with verified live
cross-language numerical parity:

1. **Ecological Effect-Size Engine (`src/effect_sizes.jl`)**:
   - `EffectSizeTable` (`Tables.jl`-compatible) and `escalc(measure; ...)` supporting
     `:lnRR` (Hedges 1999), `:lnRR_lajeunesse` (Lajeunesse 2015 small-sample correction),
     `:hedges_g` (exact $J(df)$ with unbiased `:UB` or large-sample `:LS` variance),
     `:cohens_d`, `:fishers_z` (+ `z_to_r`), `:log_or`, `:log_rr`, `:raw_mean`,
     `:raw_diff`, and `:logit_prop`, plus Geary's normality check (`geary_check`).
2. **Fixed- & Random-Effects Synthesis (`src/random_effects.jl`)**:
   - `fit_meta_analysis(yi, vi; method = :REML, hksj = false, level = 0.95)` supporting
     `:FE`, `:DL`, `:REML`, `:ML`, `:PM`, `:SJ`, and `:HE`, with Viechtbauer (2007)
     Q-profile `tau2_ci`, Cochran's `Q`, `I2`, `H2`, site-level `prediction_interval`
     (Higgins–Thompson–Spiegelhalter $t_{k-2}$ and `metafor::predict.rma`),
     `leave_one_out`, and `influence_diagnostics` (studentized residuals, DFFITS, Cook's D,
     leverage, `tau2_del`, and Baujat coordinates).
3. **Meta-Regression, Multilevel/Phylogenetic REML & CR2 (`src/multilevel.jl`)**:
   - `fit_meta_regression` with omnibus `QM`, residual `QE`, pseudo-`R2`, and HKSJ.
   - `fit_multilevel_meta` estimating between-cluster $\sigma_{\text{between}}^2$,
     within-cluster $\sigma_{\text{within}}^2$, and phylogenetic $\sigma_{\text{phylo}}^2 A$
     components by REML/ML, reporting Nakagawa & Santos (2012) partitioned `I2_total`,
     `I2_between`, `I2_within`, `I2_phylo`, and `H2_phylo`.
   - `robust_variance_cr2` implementing Pustejovsky & Tipton (2018) / `clubSandwich` CR2
     bias-reduced linearization and Bell–McCaffrey Satterthwaite degrees of freedom.
4. **Proxy Transfer Bias, Publication Bias & Replication Triage (`src/bias_and_transfer.jl`)**:
   - `ProxyTransferModel` and `apply_proxy_transfer` for directional cross-taxon transfers.
   - `egger_test`, `begg_rank_test` (exact Harding 1984 permutation p-values),
     `trim_and_fill` (`:L0` / `:R0`), `pet_peese`, Vevea–Hedges step `selection_model`, and
     `failsafe_n` (`:rosenthal` / `:orwin`).
   - `ioannidis_ppv`, `winners_curse_shrinkage`, and `replication_power`.
5. **Provenance & Weak-Dependency Extensions (`src/interfaces.jl`, `ext/`)**:
   - `to_literature_parameter` returning `ModelProvenance.LiteratureParameter`
     (`:meta_analysis` or `:proxy_taxon`), plus `EcologicalInterfaces.parameter_draws` and
     `draw_weights`.
   - `DecisionAnalysis` extension: `predictive_sample_belief` (site-level predictive draws
     $\mathcal{N}(\hat{\mu}, \mathrm{SE}^2 + \hat{\tau}^2)$), `transfer_credal_set`, and
     `site_calibration_study` (`NormalStudy`).
   - `ExpertElicitation` extension: `to_mc_node` cleanly separating between-site
     variability $V \sim \mathcal{N}(0, \hat{\tau}^2)$ from parameter uncertainty
     $U \sim \mathcal{N}(\hat{\mu}, \mathrm{SE}^2)$.
   - `ResilienceCore` extension: `meta_derivation_event`.

## Quick Example

```julia
using EcologicalMetaAnalysis

tbl = escalc(
    :lnRR_lajeunesse;
    m1 = [48.2, 31.5, 22.8, 64.0, 29.6, 52.0],
    sd1 = [7.4, 6.2, 4.9, 9.8, 5.4, 10.4],
    n1 = [12, 10, 9, 16, 10, 12],
    m2 = [34.5, 26.8, 24.1, 42.5, 22.0, 49.2],
    sd2 = [6.1, 5.5, 4.7, 7.6, 4.5, 9.5],
    n2 = [12, 10, 9, 16, 10, 12]
)

res = fit_meta_analysis(tbl; method = :REML, hksj = true)
pi_site = prediction_interval(res; method = :hts)
lp = to_literature_parameter(
    res, :biomass_lnRR, "CO2 woody biomass response", "lnRR",
    ["Curtis1998"], "Woody plants"; use_prediction_interval = true
)
```

## Vignettes & Documentation

Executed Quarto vignettes live in `vignettes/` and are synced into `docs/src/tutorials/`
via `scripts/sync_vignettes.jl`:

- `vignettes/01_ecological_meta_analysis_and_prediction_intervals`: Log response ratios,
  Geary's normality check, all 7 heterogeneity estimators, Q-profile CI, site-level
  prediction intervals, leave-one-out and Baujat influence diagnostics, and provenance
  recording.
- `vignettes/02_multilevel_phylogenetic_and_transfer_bias`: Meta-regression, three-level
  phylogenetic REML with Nakagawa–Santos partitioned $I^2$, CR2 cluster-robust variance,
  second-order Monte Carlo (`V`/`U`) decoupling, and cross-taxon proxy credal decisions.
- `vignettes/03_publication_bias_replication_and_voi`: Egger/Begg/trim-and-fill/PET-PEESE/
  Vevea–Hedges selection models, Ioannidis PPV, winner's curse shrinkage, replication
  power, and site-calibration EVSI/ENBS pilot optimization.

## Licence

MIT License (see [LICENSE](LICENSE)).
