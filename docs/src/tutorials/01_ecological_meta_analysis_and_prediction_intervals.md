# Ecological Meta-Analysis, Heterogeneity Estimators, and Site-Level Prediction Intervals
Simon Frost

- [Motivation: Why Grand-Mean Confidence Intervals Mislead Site-Level
  Decisions](#motivation-why-grand-mean-confidence-intervals-mislead-site-level-decisions)
- [Computing Ecological Log Response Ratios and Geary’s Normality
  Check](#computing-ecological-log-response-ratios-and-gearys-normality-check)
- [Comparing Seven Heterogeneity Estimators, HKSJ, and Q-Profile
  Intervals](#comparing-seven-heterogeneity-estimators-hksj-and-q-profile-intervals)
- [Leave-One-Out Sensitivity and Influence / Baujat
  Diagnostics](#leave-one-out-sensitivity-and-influence--baujat-diagnostics)
- [Exporting Auditable Provenance to `ModelProvenance.jl` and
  `ResilienceCore.jl`](#exporting-auditable-provenance-to-modelprovenancejl-and-resiliencecorejl)

## Motivation: Why Grand-Mean Confidence Intervals Mislead Site-Level Decisions

When synthesizing field experiments across biomes, soils, and
species—such as woody-plant biomass responses to elevated atmospheric
$\mathrm{CO}_2$ (Curtis and Wang 1998)—ecologists routinely report a
pooled random-effects mean $\hat{\mu}$ alongside its $95\%$ confidence
interval. That confidence interval quantifies estimation uncertainty in
the **average** effect across the study population, shrinking as
$\mathrm{SE} \propto 1/\sqrt{k}$ when more primary studies accumulate.

For management and restoration decisions at a **new unmeasured site**,
however, the grand-mean confidence interval answers the wrong question
(Higgins et al. 2009; IntHout et al. 2016). Even if the average biomass
response across $k$ sites is unambiguously positive, substantial
between-study heterogeneity ($\hat{\tau}^2 > 0$) means that the true
effect
$\theta_{\text{new}} \sim \mathcal{N}(\hat{\mu}, \mathrm{SE}^2 + \hat{\tau}^2)$
at a specific focal site can still be near zero or negative. Plugging
the narrow grand-mean CI into a downstream ecological model or decision
analysis drastically understates site-level risk.

In this tutorial we walk through a complete ecological meta-analysis
workflow in `EcologicalMetaAnalysis.jl`:

1.  Computing log response ratios (`:lnRR` and Lajeunesse’s small-sample
    bias-corrected `:lnRR_lajeunesse`) with `escalc` and screening
    small-sample normality via `geary_check` (Hedges et al. 1999;
    Lajeunesse 2015).
2.  Comparing all seven canonical heterogeneity estimators (`:FE`,
    `:DL`, `:REML`, `:ML`, `:PM`, `:SJ`, `:HE`),
    Hartung–Knapp–Sidik–Jonkman (`hksj = true`) intervals, and
    Viechtbauer’s exact Q-profile confidence interval for $\tau^2$
    (Viechtbauer 2007, 2010).
3.  Contrasting the grand-mean CI against Higgins–Thompson–Spiegelhalter
    ($t_{k-2}$) site-level prediction intervals (`prediction_interval`).
4.  Auditing study-level sensitivity and influence via `leave_one_out`
    and `influence_diagnostics` (studentized residuals, DFFITS, Cook’s
    distance, and Baujat coordinates).
5.  Exporting the site-level predictive parameter into
    `ModelProvenance.LiteratureParameter` (`to_literature_parameter`)
    and `ResilienceCore.DerivationEvent` (`meta_derivation_event`).

See the companion tutorials for [multilevel phylogenetic synthesis and
cross-taxon transfer
bias](02_multilevel_phylogenetic_and_transfer_bias.md)
and [publication bias, replication shrinkage, and site-calibration
VOI](03_publication_bias_replication_and_voi.md).

## Computing Ecological Log Response Ratios and Geary’s Normality Check

We assemble a realistic 16-trial synthesis of elevated-$\mathrm{CO}_2$
woody-plant biomass experiments inspired by Curtis and Wang (1998),
spanning temperate broadleaf, boreal conifer, Mediterranean shrubland,
and nitrogen-limited plantations. Two small-sample trials
(`Boreal_Nlim_04` and `Montane_Spruce_12`) exhibit high coefficients of
variation, testing small-sample bias correction (Lajeunesse 2015).

``` julia
include("../_common.jl")
using EcologicalMetaAnalysis
using ModelProvenance
using Plots
using ResilienceCore
using Statistics
using Tables

study_labels = [
    "Oak_FACE_01", "Pine_OTC_02", "Beech_SoilN_03", "Boreal_Nlim_04",
    "Poplar_FACE_05", "Birch_Mesocosm_06", "Spruce_OTC_07", "Maple_Forest_08",
    "Eucalypt_FACE_09", "Aspen_FACE_10", "Sweetgum_FACE_11", "Montane_Spruce_12",
    "Alder_Nfix_13", "RedPine_Dry_14", "Willow_Riparian_15", "Larch_Subalp_16",
]

# Treatment (elevated CO2) and control (ambient CO2) biomass means (g), SDs, and replicate counts
m1 = [48.2, 31.5, 22.8, 11.4, 64.0, 29.6, 26.1, 35.4, 52.0, 44.8, 57.5, 14.2, 41.3, 19.6, 54.8, 25.9]
sd1 = [7.4, 6.2, 4.9, 5.1, 9.8, 5.4, 4.6, 5.8, 10.4, 7.2, 8.6, 6.3, 6.8, 4.4, 8.2, 5.5]
n1 = [12, 10, 9, 5, 16, 10, 11, 14, 12, 15, 14, 5, 11, 8, 12, 9]

m2 = [34.5, 26.8, 24.1, 12.6, 42.5, 22.0, 22.4, 28.1, 49.2, 33.4, 44.0, 15.8, 27.5, 20.9, 39.2, 23.8]
sd2 = [6.1, 5.5, 4.7, 5.4, 7.6, 4.5, 4.1, 5.0, 9.5, 6.0, 7.3, 6.6, 5.2, 4.5, 6.9, 4.9]
n2 = [12, 10, 9, 5, 16, 10, 11, 14, 12, 15, 14, 5, 11, 8, 12, 9]

es_hedges = escalc(:lnRR; m1, sd1, n1, m2, sd2, n2, study_labels)
es_laj = escalc(:lnRR_lajeunesse; m1, sd1, n1, m2, sd2, n2, study_labels)
gc = geary_check(m1, sd1, n1, m2, sd2, n2; threshold = 3.0, method = :lajeunesse)

rows_es = [
    (
        study_labels[i], es_hedges.yi[i], es_laj.yi[i],
        es_hedges.vi[i], es_laj.vi[i], gc.scores[i], gc.passed[i],
    )
    for i in eachindex(study_labels)
]
md_table(
    ["Study", "lnRR (Hedges)", "lnRRΔ (Lajeunesse)", "v (LS)", "v (LS2)", "Geary", "Pass (≥ 3)"],
    rows_es; digits = 4
)
```

| Study | lnRR (Hedges) | lnRRΔ (Lajeunesse) | v (LS) | v (LS2) | Geary | Pass (≥ 3) |
|:---|---:|---:|---:|---:|---:|---:|
| Oak*FACE*01 | 0.3344 | 0.3341 | 0.0046 | 0.0046 | 19.1922 | yes |
| Pine*OTC*02 | 0.1616 | 0.1614 | 0.0081 | 0.0081 | 15.0331 | yes |
| Beech*SoilN*03 | -0.0555 | -0.055 | 0.0094 | 0.0094 | 13.5819 | yes |
| Boreal*Nlim*04 | -0.1001 | -0.0984 | 0.0768 | 0.0782 | 4.7603 | yes |
| Poplar*FACE*05 | 0.4094 | 0.4091 | 0.0035 | 0.0035 | 22.0243 | yes |
| Birch*Mesocosm*06 | 0.2967 | 0.2963 | 0.0075 | 0.0075 | 15.083 | yes |
| Spruce*OTC*07 | 0.1529 | 0.1528 | 0.0059 | 0.0059 | 17.7174 | yes |
| Maple*Forest*08 | 0.2309 | 0.2308 | 0.0042 | 0.0042 | 20.6592 | yes |
| Eucalypt*FACE*09 | 0.0554 | 0.0555 | 0.0064 | 0.0065 | 16.967 | yes |
| Aspen*FACE*10 | 0.2937 | 0.2934 | 0.0039 | 0.0039 | 21.2062 | yes |
| Sweetgum*FACE*11 | 0.2676 | 0.2674 | 0.0036 | 0.0036 | 22.1568 | yes |
| Montane*Spruce*12 | -0.1068 | -0.1045 | 0.0743 | 0.0756 | 4.8 | yes |
| Alder*Nfix*13 | 0.4067 | 0.4063 | 0.0057 | 0.0057 | 17.1501 | yes |
| RedPine*Dry*14 | -0.0642 | -0.064 | 0.0121 | 0.0121 | 12.2176 | yes |
| Willow*Riparian*15 | 0.335 | 0.3347 | 0.0044 | 0.0045 | 19.2785 | yes |
| Larch*Subalp*16 | 0.0846 | 0.0847 | 0.0097 | 0.0097 | 13.7455 | yes |

All 16 of 16 trials pass Geary’s diagnostic at the `≥ 3.0` threshold
(100% pass rate; 0 flagged). Even so, the two small-sample, high-CV
trials `Boreal_Nlim_04` (Geary score 4.76) and `Montane_Spruce_12`
(Geary score 4.8) sit closest to the cutoff—well below the remaining 14
trials (minimum 12.22)—and show the largest small-sample Lajeunesse
shifts in both `yi` and second-order variance `vi`. Because
`EffectSizeTable` implements `Tables.jl`, it integrates directly with
tabular pipelines and `fit_meta_analysis`.

## Comparing Seven Heterogeneity Estimators, HKSJ, and Q-Profile Intervals

We fit the Lajeunesse-corrected log response ratios across all seven
estimators in `VALID_META_METHODS`, plus REML with the
Hartung–Knapp–Sidik–Jonkman (`hksj = true`) small-sample variance
adjustment.

``` julia
methods_order = (:FE, :DL, :REML, :ML, :PM, :SJ, :HE)
fits = Dict(m => fit_meta_analysis(es_laj; method = m) for m in methods_order)
fit_reml = fits[:REML]
fit_hksj = fit_meta_analysis(es_laj; method = :REML, hksj = true)

est_rows = Any[]
for m in methods_order
    r = fits[m]
    pi_r = prediction_interval(r; method = :hts)
    push!(
        est_rows,
        (
            m, r.mu, r.se,
            "[$(fmt(r.ci_lower; digits = 3)), $(fmt(r.ci_upper; digits = 3))]",
            r.tau2, 100.0 * r.I2,
            "[$(fmt(pi_r.lower; digits = 3)), $(fmt(pi_r.upper; digits = 3))]",
        )
    )
end
pi_hk = prediction_interval(fit_hksj; method = :hts)
push!(
    est_rows,
    (
        "REML (HKSJ)", fit_hksj.mu, fit_hksj.se,
        "[$(fmt(fit_hksj.ci_lower; digits = 3)), $(fmt(fit_hksj.ci_upper; digits = 3))]",
        fit_hksj.tau2, 100.0 * fit_hksj.I2,
        "[$(fmt(pi_hk.lower; digits = 3)), $(fmt(pi_hk.upper; digits = 3))]",
    )
)

md_table(
    ["Estimator", "μ̂ (lnRR)", "SE", "95% Grand-Mean CI", "τ̂²", "I² (%)", "95% Site-Level PI"],
    est_rows; digits = 4
)
```

| Estimator   | μ̂ (lnRR) |     SE | 95% Grand-Mean CI |     τ̂² |  I² (%) | 95% Site-Level PI |
|:------------|---------:|-------:|------------------:|-------:|--------:|------------------:|
| `:FE`       |   0.2446 | 0.0197 |  \[0.206, 0.283\] |    0.0 |  68.814 |  \[0.202, 0.287\] |
| `:DL`       |   0.2119 | 0.0372 |  \[0.139, 0.285\] | 0.0139 |  68.814 | \[-0.053, 0.477\] |
| `:REML`     |     0.21 |  0.039 |  \[0.134, 0.286\] | 0.0159 | 71.6263 | \[-0.073, 0.493\] |
| `:ML`       |   0.2116 | 0.0375 |  \[0.138, 0.285\] | 0.0142 |  69.252 |  \[-0.056, 0.48\] |
| `:PM`       |    0.209 |   0.04 |  \[0.131, 0.287\] | 0.0171 | 73.0095 | \[-0.084, 0.502\] |
| `:SJ`       |   0.2064 | 0.0428 |   \[0.123, 0.29\] | 0.0205 | 76.4787 | \[-0.114, 0.527\] |
| `:HE`       |    0.209 |   0.04 |   \[0.13, 0.287\] | 0.0171 | 73.1042 | \[-0.085, 0.503\] |
| REML (HKSJ) |     0.21 | 0.0399 |  \[0.125, 0.295\] | 0.0159 | 71.6263 | \[-0.074, 0.494\] |

Look closely at the table above contrasting the REML grand-mean 95%
confidence interval (wholly positive and far from zero) against the
Higgins–Thompson–Spiegelhalter 95% site-level prediction interval, which
spans below zero. Despite a strongly positive average biomass gain
across the meta-analysis, substantial between-site heterogeneity
($\hat{\tau}^2 > 0$, confirmed by Viechtbauer’s Q-profile 95% CI below)
means a newly planted stand can still experience zero or slightly
negative biomass response under nutrient or drought limitation.

``` julia
pi_reml = prediction_interval(fit_reml; method = :hts)
ord = sortperm(es_laj.yi)
y_ord = es_laj.yi[ord]
se_ord = es_laj.sei[ord]
lbl_ord = es_laj.study_labels[ord]
k = length(y_ord)
y_pos = collect(1:k)

p_forest = Plots.plot(;
    size = (780, 510),
    xlabel = "Log Response Ratio (lnRR, elevated vs ambient CO₂)",
    ylabel = "",
    title = "Forest Plot: Grand-Mean 95% CI vs Site-Level 95% Prediction Interval",
    yticks = (vcat([-1.0, -2.2], y_pos), vcat(["REML Grand Mean CI", "Site-Level 95% PI"], lbl_ord)),
    xlims = (-0.75, 0.78),
    ylims = (-3.0, k + 1.0),
    legend = :topleft
)
Plots.vline!(p_forest, [0.0]; color = :gray40, linestyle = :dash, linewidth = 1.2, label = "Null effect (lnRR = 0)")
for i in 1:k
    ci_l = y_ord[i] - 1.96 * se_ord[i]
    ci_u = y_ord[i] + 1.96 * se_ord[i]
    Plots.plot!(p_forest, [ci_l, ci_u], [y_pos[i], y_pos[i]]; color = :steelblue, linewidth = 1.6, label = "")
end
Plots.scatter!(
    p_forest, y_ord, y_pos;
    color = :steelblue, markersize = 4.5, markerstrokewidth = 0.5, label = "Primary trial ± 95% CI"
)
# Grand-mean 95% CI
Plots.plot!(
    p_forest, [fit_reml.ci_lower, fit_reml.ci_upper], [-1.0, -1.0];
    color = :firebrick, linewidth = 5.0, label = "REML 95% Grand-Mean CI"
)
Plots.scatter!(p_forest, [fit_reml.mu], [-1.0]; color = :firebrick, markershape = :diamond, markersize = 6, label = "")
# Site-level 95% PI
Plots.plot!(
    p_forest, [pi_reml.lower, pi_reml.upper], [-2.2, -2.2];
    color = :darkorange, linewidth = 4.0, linestyle = :solid, label = "Site-Level 95% PI (t, df = k - 2)"
)
Plots.scatter!(p_forest, [pi_reml.estimate], [-2.2]; color = :darkorange, markershape = :circle, markersize = 5.5, label = "")

png_figure(p_forest)
```

![](01_ecological_meta_analysis_and_prediction_intervals_files/figure-commonmark/cell-4-output-1.png)

## Leave-One-Out Sensitivity and Influence / Baujat Diagnostics

Next we run `leave_one_out` and `influence_diagnostics` (matching
Viechtbauer (2010)) to check whether any single experiment drives the
heterogeneity estimate $\hat{\tau}^2$ or pooled effect $\hat{\mu}$.

``` julia
l1o = leave_one_out(fit_reml)
inf = influence_diagnostics(fit_reml)

top_idx = sortperm(inf.cook_d; rev = true)[1:6]
diag_rows = [
    (
        inf.study_labels[i], l1o.mu[i], inf.tau2_del[i],
        inf.rstudent[i], inf.dffits[i], inf.cook_d[i], inf.baujat_x[i], inf.baujat_y[i],
    )
    for i in top_idx
]
md_table(
    ["Study", "μ̂(-i)", "τ̂²(-i)", "rstudent", "DFFITS", "Cook's D", "Baujat X", "Baujat Y"],
    diag_rows; digits = 4
)
```

| Study              |  μ̂(-i) | τ̂²(-i) | rstudent |  DFFITS | Cook’s D | Baujat X | Baujat Y |
|:-------------------|-------:|-------:|---------:|--------:|---------:|---------:|---------:|
| Beech*SoilN*03     |  0.231 | 0.0117 |   -1.913 | -0.5912 |   0.2908 |    2.775 |   0.3388 |
| RedPine*Dry*14     | 0.2287 | 0.0125 |   -1.817 | -0.5122 |     0.23 |   2.6752 |   0.2583 |
| Poplar*FACE*05     | 0.1949 | 0.0139 |   1.5611 |  0.4101 |   0.1504 |   2.0447 |   0.1525 |
| Alder*Nfix*13      | 0.1962 | 0.0148 |    1.413 |  0.3626 |   0.1248 |   1.7799 |   0.1221 |
| Eucalypt*FACE*09   | 0.2221 |  0.015 |  -1.0984 | -0.3181 |   0.0971 |   1.0672 |   0.0944 |
| Willow*Riparian*15 | 0.1992 | 0.0168 |   0.8944 |  0.2716 |   0.0769 |   0.7627 |   0.0685 |

``` julia
p_baujat = Plots.scatter(
    inf.baujat_x, inf.baujat_y;
    color = :teal, markersize = 6, alpha = 0.85, label = "",
    xlabel = "Contribution to heterogeneity Q (Baujat X)",
    ylabel = "Influence on pooled μ̂ (Baujat Y)",
    title = "(a) Baujat Influence Plot",
    xlims = (-0.2, maximum(inf.baujat_x) * 1.18),
    ylims = (-0.015, maximum(inf.baujat_y) * 1.18)
)
for i in top_idx[1:3]
    Plots.annotate!(
        p_baujat,
        (inf.baujat_x[i] - 0.10, inf.baujat_y[i], Plots.text(inf.study_labels[i], 7, :right, :gray20))
    )
end

re_methods = (:DL, :REML, :ML, :PM, :SJ, :HE)
t2_vals = [fits[m].tau2 for m in re_methods]
p_tau = Plots.bar(
    collect(1:length(re_methods)), t2_vals;
    xticks = (1:length(re_methods), String.(re_methods)),
    color = :slateblue, alpha = 0.8, label = "Point τ̂²",
    ylabel = "Estimated heterogeneity τ̂²",
    xlabel = "Estimator",
    title = "(b) τ̂² Across Estimators & Q-Profile 95% CI",
    ylims = (0.0, fit_reml.tau2_ci[2] * 1.15)
)
Plots.hline!(p_tau, [fit_reml.tau2_ci[1], fit_reml.tau2_ci[2]]; color = :firebrick, linestyle = :dash, linewidth = 1.4, label = "Q-profile 95% CI")

png_figure(Plots.plot(p_baujat, p_tau; layout = (1, 2), size = (820, 380)))
```

![](01_ecological_meta_analysis_and_prediction_intervals_files/figure-commonmark/cell-6-output-1.png)

No single trial flips the direction of the pooled effect in the
leave-one-out audit above, and all six random-effects estimators fall
cleanly inside Viechtbauer’s Q-profile 95% confidence interval for
$\tau^2$.

## Exporting Auditable Provenance to `ModelProvenance.jl` and `ResilienceCore.jl`

Finally, we convert the fitted meta-analysis into a
grade-`:meta_analysis` `ModelProvenance.LiteratureParameter` (defaulting
to the site-level prediction interval rather than the grand-mean CI, and
tagging `uncertainty_axis = :mixed` because $\hat{\tau}^2 > 0$) and emit
an immutable `ResilienceCore.DerivationEvent` carrying all statistical
witnesses.

``` julia
lp_site = to_literature_parameter(
    fit_reml,
    :co2_biomass_lnRR,
    "Woody plant biomass log response ratio under elevated CO2",
    "lnRR",
    ["Curtis1998", "Lajeunesse2015"],
    "Temperate and boreal woody plants";
    use_prediction_interval = true
)
ev = meta_derivation_event(fit_reml, :co2_biomass_lnRR)

md_table(
    ["Field", "Value"],
    [
        ("LiteratureParameter name", lp_site.name),
        ("Evidence grade", lp_site.grade),
        ("Uncertainty axis", lp_site.uncertainty_axis),
        ("Point value (μ̂)", lp_site.value),
        ("Site-level PI bounds", "[$(fmt(lp_site.lower)), $(fmt(lp_site.upper))]"),
        ("DerivationEvent verification", ev.verification),
        ("DerivationEvent error_bound (SE_pred)", ev.error_bound),
    ];
    digits = 4
)
```

| Field                                 |               Value |
|:--------------------------------------|--------------------:|
| LiteratureParameter name              | `:co2_biomass_lnRR` |
| Evidence grade                        |    `:meta_analysis` |
| Uncertainty axis                      |            `:mixed` |
| Point value (μ̂)                       |                0.21 |
| Site-level PI bounds                  |   \[-0.073, 0.493\] |
| DerivationEvent verification          |  `:checked_runtime` |
| DerivationEvent error*bound (SE*pred) |              0.1321 |

```@raw html
<div id="refs" class="references csl-bib-body hanging-indent">
```

```@raw html
<div id="ref-Curtis1998" class="csl-entry">
```

Curtis, Peter S., and Xianzhong Wang. 1998. “A Meta-Analysis of Elevated
CO2 Effects on Woody Plant Mass, Form, and Physiology.” *Oecologia* 113
(3): 299–313. <https://doi.org/10.1007/s004420050381>.

```@raw html
</div>
```

```@raw html
<div id="ref-Hedges1999" class="csl-entry">
```

Hedges, Larry V., Jessica Gurevitch, and Peter S. Curtis. 1999. “The
Meta-Analysis of Response Ratios in Experimental Ecology.” *Ecology* 80
(4): 1150–56.
[https://doi.org/10.1890/0012-9658(1999)080\[1150:TMAORR\]2.0.CO;2](https://doi.org/10.1890/0012-9658(1999)080[1150:TMAORR]2.0.CO;2).

```@raw html
</div>
```

```@raw html
<div id="ref-Higgins2009" class="csl-entry">
```

Higgins, Julian P. T., Simon G. Thompson, and David J. Spiegelhalter.
2009. “A Re-Evaluation of Random-Effects Meta-Analysis.” *Journal of the
Royal Statistical Society: Series A* 172 (1): 137–59.
<https://doi.org/10.1111/j.1467-985X.2008.00552.x>.

```@raw html
</div>
```

```@raw html
<div id="ref-IntHout2016" class="csl-entry">
```

IntHout, Joanna, John P. A. Ioannidis, Maroeska M. Rovers, and Jelle J.
Goeman. 2016. “Plea for Routinely Presenting Prediction Intervals in
Meta-Analysis.” *BMJ Open* 6 (7): e010247.
<https://doi.org/10.1136/bmjopen-2015-010247>.

```@raw html
</div>
```

```@raw html
<div id="ref-Lajeunesse2015" class="csl-entry">
```

Lajeunesse, Marc J. 2015. “Bias and Correction for the Log Response
Ratio in Ecological Meta-Analysis.” *Ecology* 96 (8): 2056–63.
<https://doi.org/10.1890/14-2402.1>.

```@raw html
</div>
```

```@raw html
<div id="ref-Viechtbauer2007" class="csl-entry">
```

Viechtbauer, Wolfgang. 2007. “Confidence Intervals for the Amount of
Heterogeneity in Meta-Analysis.” *Statistics in Medicine* 26 (1): 37–52.
<https://doi.org/10.1002/sim.2514>.

```@raw html
</div>
```

```@raw html
<div id="ref-Viechtbauer2010" class="csl-entry">
```

Viechtbauer, Wolfgang. 2010. “Conducting Meta-Analyses in R with the
Metafor Package.” *Journal of Statistical Software* 36 (3): 1–48.
<https://doi.org/10.18637/jss.v036.i03>.

```@raw html
</div>
```

```@raw html
</div>
```
