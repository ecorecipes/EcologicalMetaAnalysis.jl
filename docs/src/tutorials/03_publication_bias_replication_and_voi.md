# Publication Bias, Replication Shrinkage, and Site-Calibration Value of Information
Simon Frost

- [Motivation: From Biased Literatures to Worthwhile Local Pilot
  Studies](#motivation-from-biased-literatures-to-worthwhile-local-pilot-studies)
- [Auditing Publication Bias in an Ecological Restoration
  Literature](#auditing-publication-bias-in-an-ecological-restoration-literature)
- [Meta-Research Triage: Ioannidis PPV, Winner’s Curse Shrinkage, and
  Replication
  Power](#meta-research-triage-ioannidis-ppv-winners-curse-shrinkage-and-replication-power)
- [Site-Calibration Value of Information (EVSI and
  ENBS)](#site-calibration-value-of-information-evsi-and-enbs)

## Motivation: From Biased Literatures to Worthwhile Local Pilot Studies

Published ecological meta-analyses frequently suffer from **selective
reporting**: small, noisy trials are disproportionately published when
they achieve statistical significance ($p < 0.05$), inflating apparent
pooled effects and misleading conservation investments (Egger et al.
1997; Vevea and Hedges 1995; Ioannidis 2005). Even when publication bias
is corrected, high between-site heterogeneity ($\tau^2 > 0$) means a
manager facing a high-stakes local intervention must decide whether to
act immediately on the global synthesis or fund a local
**site-calibration pilot study** first.

In this tutorial we couple `EcologicalMetaAnalysis.jl` with
`DecisionAnalysis.jl` to execute an end-to-end bias audit, replication
triage, and site-calibration Expected Value of Sample Information (EVSI)
/ Expected Net Benefit of Sampling (ENBS) study design:

1.  Diagnosing and adjusting for small-study publication bias using
    `egger_test`, `begg_rank_test`, Duval–Tweedie `trim_and_fill` (`:L0`
    and `:R0`), `pet_peese`, Vevea–Hedges `selection_model`, and
    `failsafe_n` (Egger et al. 1997; Duval and Tweedie 2000; Stanley and
    Doucouliagos 2014; Vevea and Hedges 1995).
2.  Quantifying Positive Predictive Value (`ioannidis_ppv`),
    truncated-normal winner’s curse shrinkage
    (`winners_curse_shrinkage`), and heterogeneity-adjusted replication
    power (`replication_power`) (Ioannidis 2005; Button et al. 2013).
3.  Sampling the **site-level predictive distribution** via
    `predictive_sample_belief` (avoiding the overconfident grand-mean CI
    trap), constructing candidate local field studies via
    `site_calibration_study`, and maximizing ENBS over pilot sample size
    $n_{\text{obs}}$!

## Auditing Publication Bias in an Ecological Restoration Literature

We simulate a 28-study synthesis of pollinator-strip habitat restoration
trials (`lnRR` of crop pollination visitation) in which non-significant
small-sample trials ($p_{\text{one-sided}} > 0.025$) were published at
only $\sim 20\%$ the rate of statistically significant trials,
generating realistic funnel asymmetry around a modest true mean
$\mu_{\text{true}} = 0.16$ and heterogeneity $\tau = 0.14$.

``` julia
include("../_common.jl")
using DecisionAnalysis
using Distributions
using EcologicalMetaAnalysis
using Plots
using Random
using Statistics

# Generate a reproducible ecological restoration literature under realistic p < 0.025 selection
rng = Xoshiro(31415)
mu_true = 0.16
tau_true = 0.14
yi_obs = Float64[]
vi_obs = Float64[]
while length(yi_obs) < 28
    se_i = 0.05 + 0.25 * rand(rng)^1.4
    theta_i = mu_true + tau_true * randn(rng)
    y_i = theta_i + se_i * randn(rng)
    p_one = ccdf(Normal(), y_i / se_i)
    keep_prob = p_one <= 0.025 ? 1.0 : 0.18
    if rand(rng) < keep_prob
        push!(yi_obs, y_i)
        push!(vi_obs, se_i^2)
    end
end

fit_naive = fit_meta_analysis(yi_obs, vi_obs; method = :REML)
eg = egger_test(fit_naive)
bg = begg_rank_test(fit_naive)
tf_l0 = trim_and_fill(fit_naive; estimator = :L0)
tf_r0 = trim_and_fill(fit_naive; estimator = :R0)
pp = pet_peese(fit_naive)
sm = selection_model(fit_naive; steps = [0.025])
fs_ros = failsafe_n(fit_naive; method = :rosenthal)
fs_orw = failsafe_n(fit_naive; method = :orwin, target = 0.10)

md_table(
    ["Method", "Estimate (μ̂)", "SE", "95% CI / Notes", "Bias Diagnostic"],
    [
        ("Naive REML (unadjusted)", fit_naive.mu, fit_naive.se, "[$(fmt(fit_naive.ci_lower)), $(fmt(fit_naive.ci_upper))]", "τ̂² = $(fmt(fit_naive.tau2; digits = 4)), I² = $(round(100 * fit_naive.I2; digits = 1))%"),
        ("Egger regression (lm)", eg.intercept, eg.intercept_se, "slope = $(fmt(eg.slope))", "t = $(fmt(eg.tval)), p = $(fmt(eg.pval; digits = 4))"),
        ("Begg rank test", fit_naive.mu, fit_naive.se, "S = $(bg.S)", "τ_b = $(fmt(bg.tau)), p = $(fmt(bg.pval; digits = 4))"),
        ("Trim-and-fill (:L0)", tf_l0.adjusted.mu, tf_l0.adjusted.se, "[$(fmt(tf_l0.adjusted.ci_lower)), $(fmt(tf_l0.adjusted.ci_upper))]", "k₀ = $(tf_l0.k0) imputed (:$(tf_l0.side))"),
        ("Trim-and-fill (:R0)", tf_r0.adjusted.mu, tf_r0.adjusted.se, "[$(fmt(tf_r0.adjusted.ci_lower)), $(fmt(tf_r0.adjusted.ci_upper))]", "k₀ = $(tf_r0.k0) imputed (:$(tf_r0.side))"),
        ("Conditional PET-PEESE", pp.estimate, pp.se, "selected :$(pp.selected)", "PET = $(fmt(pp.pet_estimate)), PEESE = $(fmt(pp.peese_estimate))"),
        ("Vevea–Hedges step model", sm.mu, sm.se, "[$(fmt(sm.ci_lower)), $(fmt(sm.ci_upper))]", "ω₂ = $(fmt(sm.weights[2])), LRT p = $(fmt(sm.lrt_pval; digits = 4))"),
        ("Fail-safe N (Rosenthal / Orwin)", fit_naive.mu, fit_naive.se, "Orwin (0.10): $(fs_orw.failsafe_n)", "Rosenthal: $(fs_ros.failsafe_n)"),
    ];
    digits = 3
)
```

| Method | Estimate (μ̂) | SE | 95% CI / Notes | Bias Diagnostic |
|:---|---:|---:|---:|---:|
| Naive REML (unadjusted) | 0.254 | 0.029 | \[0.198, 0.311\] | τ̂² = 0.0118, I² = 61.3% |
| Egger regression (lm) | 0.111 | 0.052 | slope = 1.54 | t = 2.495, p = 0.0193 |
| Begg rank test | 0.254 | 0.029 | S = 120 | τ_b = 0.317, p = 0.0177 |
| Trim-and-fill (:L0) | 0.188 | 0.032 | \[0.127, 0.25\] | k₀ = 11 imputed (:left) |
| Trim-and-fill (:R0) | 0.237 | 0.029 | \[0.18, 0.294\] | k₀ = 3 imputed (:left) |
| Conditional PET-PEESE | 0.185 | 0.028 | selected :PEESE | PET = 0.111, PEESE = 0.185 |
| Vevea–Hedges step model | 0.13 | 0.06 | \[0.012, 0.248\] | ω₂ = 0.072, LRT p = 0.0001 |
| Fail-safe N (Rosenthal / Orwin) | 0.254 | 0.029 | Orwin (0.10): 36 | Rosenthal: 2105 |

Every diagnostic in the table above flags the strong small-study bias:
Egger’s weighted regression detects marked funnel asymmetry,
`trim_and_fill(:L0)` imputes missing studies on the left side of the
funnel, and the Vevea–Hedges step selection model estimates a sharply
reduced publication probability $\hat{\omega}_2 < 1$ for non-significant
trials while pulling the bias-adjusted mean much closer to the true
data-generating value $\mu_{\text{true}} = 0.16$.

``` julia
sei_obs = sqrt.(vi_obs)
se_grid = range(0.0, maximum(sei_obs) * 1.08; length = 100)
p_funnel = Plots.plot(;
    size = (740, 440),
    yflip = true,
    xlabel = "Observed effect size (lnRR)",
    ylabel = "Standard error (SE)",
    title = "Funnel Plot with Trim-and-Fill Imputations and Bias-Adjusted Estimates",
    legend = :topright
)
Plots.plot!(p_funnel, fit_naive.mu .- 1.96 .* se_grid, se_grid; color = :gray60, linestyle = :dash, label = "95% pseudo-CI (naive)")
Plots.plot!(p_funnel, fit_naive.mu .+ 1.96 .* se_grid, se_grid; color = :gray60, linestyle = :dash, label = "")
Plots.scatter!(p_funnel, yi_obs, sei_obs; color = :steelblue, markersize = 5.5, label = "Observed studies (k = $(length(yi_obs)))")
if tf_l0.k0 > 0
    Plots.scatter!(
        p_funnel, tf_l0.imputed_yi, sqrt.(tf_l0.imputed_vi);
        color = :white, markerstrokecolor = :darkorange, markerstrokewidth = 1.8,
        markersize = 5.5, label = "Trim-and-fill imputed (k₀ = $(tf_l0.k0))"
    )
end
Plots.vline!(p_funnel, [mu_true]; color = :black, linestyle = :dot, linewidth = 1.8, label = "True μ = 0.16")
Plots.vline!(p_funnel, [fit_naive.mu]; color = :firebrick, linewidth = 1.8, label = "Naive REML ($(fmt(fit_naive.mu)))")
Plots.vline!(p_funnel, [tf_l0.adjusted.mu]; color = :darkorange, linewidth = 1.8, label = "Trim-and-fill ($(fmt(tf_l0.adjusted.mu)))")
Plots.vline!(p_funnel, [sm.mu]; color = :forestgreen, linewidth = 1.8, label = "Vevea–Hedges ($(fmt(sm.mu)))")

png_figure(p_funnel)
```

![](03_publication_bias_replication_and_voi_files/figure-commonmark/cell-3-output-1.png)

## Meta-Research Triage: Ioannidis PPV, Winner’s Curse Shrinkage, and Replication Power

When evaluating individual primary studies before inclusion or
replication, three quantitative checks prevent over-investing in
inflated claims:

- `ioannidis_ppv`: posterior probability that a nominally significant
  finding is true given pre-study odds $R$, statistical power
  $1 - \beta$, significance level $\alpha$, and researcher bias $u$
  (Ioannidis 2005).
- `winners_curse_shrinkage`: exact truncated-normal conditional MLE
  shrinkage for statistically significant discoveries (Button et al.
  2013).
- `replication_power`: exact replication power accounting for
  sample-size scaling and between-site heterogeneity $\tau^2$.

``` julia
wc_cases = [
    ("Borderline discovery (z = 2.05)", 0.205, 0.10),
    ("Moderate discovery (z = 2.60)", 0.260, 0.10),
    ("Strong discovery (z = 4.20)", 0.420, 0.10),
]
wc_rows = Any[]
for (lbl, est, se_v) in wc_cases
    wc = winners_curse_shrinkage(est, se_v; alpha = 0.05)
    rp_1x = replication_power(wc.shrunk_estimate, se_v; n_orig = 25, n_rep = 25, tau2 = sm.tau2)
    rp_2x = replication_power(wc.shrunk_estimate, se_v; n_orig = 25, n_rep = 50, tau2 = sm.tau2)
    push!(
        wc_rows,
        (lbl, est, wc.shrunk_estimate, wc.inflation_factor, 100.0 * rp_1x.power, 100.0 * rp_2x.power)
    )
end
md_table(
    ["Primary Finding", "Observed", "Shrunk MLE", "Inflation (×)", "1× Rep Power (%)", "2× Rep Power (%)"],
    wc_rows; digits = 3
)
```

| Primary Finding | Observed | Shrunk MLE | Inflation (×) | 1× Rep Power (%) | 2× Rep Power (%) |
|:---|---:|---:|---:|---:|---:|
| Borderline discovery (z = 2.05) | 0.205 | 0.053 | 3.855 | 23.423 | 35.241 |
| Moderate discovery (z = 2.60) | 0.26 | 0.147 | 1.765 | 39.098 | 54.471 |
| Strong discovery (z = 4.20) | 0.42 | 0.416 | 1.009 | 92.164 | 97.745 |

A borderline significant primary finding ($z = 2.05$) suffers massive
winner’s curse inflation (`> 2×` overstatement), collapsing 1:1
replication power once heterogeneity is accounted for!

## Site-Calibration Value of Information (EVSI and ENBS)

Now consider a regional land manager deciding whether to subsidize
pollinator-strip conversion (`:install_strips`) versus maintaining
business-as-usual (`:status_quo`) across a focal catchment. Installing
strips incurs a fixed implementation cost equivalent to `0.18` `lnRR`
units of yield-equivalent net benefit (scale `100` currency units per
`0.10` `lnRR`, so net payoff is `1000 * (effect - 0.18)` versus `0` for
`:status_quo`).

Using our bias-adjusted synthesis (modeled via a random-effects
`MetaAnalysisResult` matched to `sm.mu` and `sm.tau2`, or directly from
`tf_l0.adjusted`), we build:

1.  A **site-level predictive** `DecisionAnalysis.SampleBelief` via
    `predictive_sample_belief(tf_l0.adjusted, :effect; n_draws = 3000)`
    whose spread reflects $\sqrt{\mathrm{SE}^2 + \hat{\tau}^2}$.
2.  A sequence of candidate local field-calibration pilot studies
    (`NormalStudy`) via `site_calibration_study` across pilot sizes
    $n_{\text{obs}} \in \{2, 4, 8, 12, 20, 30, 50\}$ with local per-plot
    measurement SD `site_sd = 0.45` and study cost
    `cost(n) = 4.0 + 1.0 * n`.

``` julia
belief_site = predictive_sample_belief(tf_l0.adjusted, :effect; n_draws = 3000, rng = Xoshiro(77))
# Compare against an overconfident grand-mean-only belief (ignoring tau2!)
fit_fe_narrow = fit_meta_analysis(yi_obs, vi_obs; method = :FE)
belief_overconf = predictive_sample_belief(fit_fe_narrow, :effect; n_draws = 3000, rng = Xoshiro(77))

function build_pollination_problem(belief)
    draws = belief.draws.effect
    n = length(draws)
    payoff_mat = Matrix{Float64}(undef, 2, n)
    for i in 1:n
        payoff_mat[1, i] = 0.0
        payoff_mat[2, i] = 1000.0 * (draws[i] - 0.18)
    end
    pt = PayoffTable([:status_quo, :install_strips], belief.states, payoff_mat)
    return DecisionProblem(pt, belief)
end

dp_site = build_pollination_problem(belief_site)
dp_overconf = build_pollination_problem(belief_overconf)
evpi_site = evpi(dp_site, SampleAverage())
evpi_overconf = evpi(dp_overconf, SampleAverage())

n_grid = [2, 4, 8, 12, 20, 30, 50]
site_sd = 0.45
evsi_vals = Float64[]
enbs_vals = Float64[]
cost_vals = Float64[]
for n_obs in n_grid
    c = 4.0 + 1.0 * n_obs
    study = site_calibration_study(tf_l0.adjusted, :effect; site_sd, n_obs, cost = c)
    is_study = ImportanceSampling(belief_site, study; seed = 42, datasets = 900)
    est = evsi(dp_site, is_study; seed = 42)
    nb = enbs(est; cost = c)
    push!(evsi_vals, est.value)
    push!(enbs_vals, nb.value)
    push!(cost_vals, c)
end
best_idx = argmax(enbs_vals)

md_table(
    ["Belief / Study", "Pilot n_obs", "Study Cost", "EVPI / EVSI", "ENBS", "Decision"],
    vcat(
        [
            ("Overconfident FE belief (ignores τ²)", "—", 0.0, evpi_overconf.value, "—", "Severe undervaluation of local sampling"),
            ("Site-level predictive belief (EVPI)", "—", 0.0, evpi_site.value, "—", "Upper bound on any local study"),
        ],
        [
            (
                "Local pilot NormalStudy", n_grid[i], cost_vals[i], evsi_vals[i], enbs_vals[i],
                i == best_idx ? "**Optimal pilot**" : (enbs_vals[i] > 0 ? "Net positive" : "Over-sampled")
            )
            for i in eachindex(n_grid)
        ]
    );
    digits = 2
)
```

| Belief / Study | Pilot n_obs | Study Cost | EVPI / EVSI | ENBS | Decision |
|:---|---:|---:|---:|---:|---:|
| Overconfident FE belief (ignores τ²) | — | 0 | 0.02 | — | Severe undervaluation of local sampling |
| Site-level predictive belief (EVPI) | — | 0 | 51.28 | — | Upper bound on any local study |
| Local pilot NormalStudy | 2 | 6 | 17.68 | 11.68 | Net positive |
| Local pilot NormalStudy | 4 | 8 | 24.46 | 16.46 | Net positive |
| Local pilot NormalStudy | 8 | 12 | 31.38 | 19.38 | **Optimal pilot** |
| Local pilot NormalStudy | 12 | 16 | 35.03 | 19.03 | Net positive |
| Local pilot NormalStudy | 20 | 24 | 38.84 | 14.84 | Net positive |
| Local pilot NormalStudy | 30 | 34 | 41.2 | 7.2 | Net positive |
| Local pilot NormalStudy | 50 | 54 | 43.45 | -10.55 | Over-sampled |

Look at the dramatic decision-analytic consequence of between-site
heterogeneity: under the overconfident fixed-effect belief
(`evpi_overconf`, printed alongside the site-level EVPI in the figure
below), a planner undervalues local data collection; under the true
site-level predictive belief (`evpi_site`), funding a targeted local
pilot of optimal size delivers positive Expected Net Benefit of Sampling
(ENBS), avoiding costly misallocation at sites where local pollination
response falls below the `0.18` break-even threshold.

``` julia
# Panel (a): Ioannidis PPV curves
pw_grid = collect(range(0.10, 0.95; length = 60))
p_ppv = Plots.plot(;
    xlabel = "Statistical power (1 - β)",
    ylabel = "Positive Predictive Value (PPV)",
    title = "(a) Ioannidis PPV (R = 0.2, α = 0.05)",
    ylims = (0.0, 1.05),
    legend = :topleft
)
for (u, col, lbl) in ((0.0, :navy, "No bias (u = 0.0)"), (0.2, :darkorange, "Moderate bias (u = 0.2)"), (0.5, :firebrick, "High bias (u = 0.5)"))
    Plots.plot!(p_ppv, pw_grid, [ioannidis_ppv(0.2, pw, 0.05, u) for pw in pw_grid]; color = col, label = lbl)
end
Plots.hline!(p_ppv, [0.5]; color = :gray50, linestyle = :dash, linewidth = 1.0, label = "PPV = 0.50")

# Panel (b): Site-calibration EVSI & ENBS vs pilot sample size
p_voi = Plots.plot(
    n_grid, evsi_vals;
    marker = :circle, color = :steelblue, label = "Site-calibration EVSI",
    xlabel = "Local pilot sample size (n_obs)",
    ylabel = "Expected value / net benefit",
    title = "(b) Site-Calibration EVSI & ENBS",
    ylims = (min(-10.0, minimum(enbs_vals) - 4.0), evpi_site.value * 1.15),
    legend = :bottomleft
)
Plots.plot!(p_voi, n_grid, enbs_vals; marker = :diamond, color = :forestgreen, label = "ENBS (EVSI - cost)")
Plots.hline!(p_voi, [evpi_site.value]; color = :navy, linestyle = :dash, label = "Site EVPI ($(fmt(evpi_site.value; digits = 1)))")
Plots.hline!(p_voi, [0.0]; color = :gray45, linestyle = :dot, label = "")
Plots.scatter!(p_voi, [n_grid[best_idx]], [enbs_vals[best_idx]]; color = :firebrick, markersize = 7, label = "Optimal n = $(n_grid[best_idx])")

png_figure(Plots.plot(p_ppv, p_voi; layout = (1, 2), size = (840, 380)))
```

![](03_publication_bias_replication_and_voi_files/figure-commonmark/cell-6-output-1.png)

```@raw html
<div id="refs" class="references csl-bib-body hanging-indent">
```

```@raw html
<div id="ref-Button2013" class="csl-entry">
```

Button, Katherine S., John P. A. Ioannidis, Claire Mokrysz, et al. 2013.
“Power Failure: Why Small Sample Size Undermines the Reliability of
Neuroscience.” *Nature Reviews Neuroscience* 14 (5): 365–76.
<https://doi.org/10.1038/nrn3475>.

```@raw html
</div>
```

```@raw html
<div id="ref-Duval2000" class="csl-entry">
```

Duval, Sue, and Richard Tweedie. 2000. “Trim and Fill: A Simple
Funnel-Plot-Based Method of Testing and Adjusting for Publication Bias
in Meta-Analysis.” *Biometrics* 56 (2): 455–63.
<https://doi.org/10.1111/j.0006-341X.2000.00455.x>.

```@raw html
</div>
```

```@raw html
<div id="ref-Egger1997" class="csl-entry">
```

Egger, Matthias, George Davey Smith, Martin Schneider, and Christoph
Minder. 1997. “Bias in Meta-Analysis Detected by a Simple, Graphical
Test.” *BMJ* 315 (7109): 629–34.
<https://doi.org/10.1136/bmj.315.7109.629>.

```@raw html
</div>
```

```@raw html
<div id="ref-Ioannidis2005" class="csl-entry">
```

Ioannidis, John P. A. 2005. “Why Most Published Research Findings Are
False.” *PLoS Medicine* 2 (8): e124.
<https://doi.org/10.1371/journal.pmed.0020124>.

```@raw html
</div>
```

```@raw html
<div id="ref-Stanley2014" class="csl-entry">
```

Stanley, T. D., and Hristos Doucouliagos. 2014. “Meta-Regression
Approximations to Reduce Publication Selection Bias.” *Research
Synthesis Methods* 5 (1): 60–78. <https://doi.org/10.1002/jrsm.1095>.

```@raw html
</div>
```

```@raw html
<div id="ref-Vevea1995" class="csl-entry">
```

Vevea, Jack L., and Larry V. Hedges. 1995. “A General Linear Model for
Estimating Effect Size in the Presence of Publication Bias.”
*Psychometrika* 60 (3): 419–35. <https://doi.org/10.1007/BF02294384>.

```@raw html
</div>
```

```@raw html
</div>
```
