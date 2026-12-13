# Multilevel Phylogenetic Meta-Analysis, CR2 Robust Variance, and Cross-Taxon Transfer Bias
Simon Frost

- [Motivation: Non-Independence, Phylogeny, and Proxy-Taxon
  Transfers](#motivation-non-independence-phylogeny-and-proxy-taxon-transfers)
- [Multilevel & Phylogenetic Synthesis with
  Moderators](#multilevel--phylogenetic-synthesis-with-moderators)
- [Second-Order Monte Carlo Decoupling (`V` vs `U`) and Proxy-Taxon
  Credal
  Transfer](#second-order-monte-carlo-decoupling-v-vs-u-and-proxy-taxon-credal-transfer)

## Motivation: Non-Independence, Phylogeny, and Proxy-Taxon Transfers

Ecological syntheses rarely consist of mutually independent
single-species trials. Multiple effect sizes are commonly nested within
the same field experiment or catchment, and species share evolutionary
history that induces phylogenetic covariance across closely related taxa
(Nakagawa and Santos 2012). Ignoring clustered and phylogenetic
dependence inflates apparent precision and misallocates heterogeneity
across biological scales.

Furthermore, conservation models frequently must parameterize an
unstudied threatened taxon by **transferring** a meta-analytic synthesis
from congeneric or functionally similar proxy species. Treating a
proxy-taxon meta-analysis as if it were an unbiased focal measurement
hides directional scaling bias and understates decision ambiguity.

This tutorial demonstrates how `EcologicalMetaAnalysis.jl` handles both
challenges end-to-end:

1.  Testing environmental moderation via `fit_meta_regression` (omnibus
    $Q_M$, residual $Q_E$, pseudo-$R^2$, and HKSJ).
2.  Fitting a three-level phylogenetic REML model via
    `fit_multilevel_meta` with study clusters, within-study residual
    heterogeneity, and a phylogenetic correlation matrix $A$,
    partitioning variance with Nakagawa & Santos’s (2012) $I^2$
    decomposition (`I2_total`, `I2_between`, `I2_within`, `I2_phylo`,
    and `H2_phylo`).
3.  Guarding fixed-effect inference against residual misspecification
    via Pustejovsky & Tipton’s (2018) CR2 bias-reduced linearization and
    Satterthwaite degrees of freedom (`robust_variance_cr2`)
    (Pustejovsky and Tipton 2018).
4.  Decoupling between-site variability ($V$) from parameter estimation
    uncertainty ($U$) using second-order Monte Carlo (`to_mc_node` via
    `ExpertElicitation.jl`) (Pouillot and Delignette-Muller 2010).
5.  Encoding directional cross-taxon transfer bias with
    `apply_proxy_transfer` (`ProxyTransferModel`) and propagating it
    into `DecisionAnalysis.CredalSet` (`transfer_credal_set`) and
    `ModelProvenance.LiteratureParameter` (`:proxy_taxon`).

## Multilevel & Phylogenetic Synthesis with Moderators

Consider a synthesis of $k = 24$ log-response-ratio estimates measuring
juvenile thermal-acclimation gain across $8$ field studies and $6$
salmonid species sharing a known ultrametric phylogenetic correlation
matrix $A$, spanning a standardized summer stream-temperature gradient
(`temp_z`).

``` julia
include("../_common.jl")
using DecisionAnalysis
using EcologicalMetaAnalysis
using ExpertElicitation
using ModelProvenance
using Plots
using Random
using Statistics

# Ultrametric phylogenetic correlation matrix across 6 related salmonid species
species_names = ["S_trutta", "S_salar", "S_alpinus", "S_fontinalis", "O_mykiss", "O_kisutch"]
A_phylo = [
    1.00 0.78 0.48 0.48 0.25 0.25
    0.78 1.00 0.48 0.48 0.25 0.25
    0.48 0.48 1.00 0.72 0.25 0.25
    0.48 0.48 0.72 1.00 0.25 0.25
    0.25 0.25 0.25 0.25 1.00 0.80
    0.25 0.25 0.25 0.25 0.80 1.00
]

study_clusters = repeat(["St1", "St2", "St3", "St4", "St5", "St6", "St7", "St8"]; inner = 3)
obs_species = [
    "S_trutta", "S_trutta", "S_salar",
    "S_salar", "S_salar", "S_trutta",
    "S_alpinus", "S_alpinus", "S_fontinalis",
    "S_fontinalis", "S_alpinus", "S_fontinalis",
    "O_mykiss", "O_mykiss", "O_kisutch",
    "O_kisutch", "O_mykiss", "O_kisutch",
    "S_trutta", "S_alpinus", "O_mykiss",
    "S_salar", "S_fontinalis", "O_kisutch",
]
temp_z = [
    -1.2, -0.4, 0.3,  -0.8, 0.1, 0.9,  -1.5, -0.6, 0.2,  -1.0, -0.2, 0.7,
    -0.5, 0.4, 1.3,   -0.2, 0.8, 1.5,  -0.9, 0.0, 1.0,   -0.6, 0.5, 1.4,
]
vi = [
    0.005, 0.006, 0.007, 0.005, 0.006, 0.007, 0.008, 0.005, 0.006, 0.007, 0.005, 0.006,
    0.004, 0.005, 0.007, 0.005, 0.006, 0.007, 0.006, 0.005, 0.006, 0.007, 0.005, 0.006,
]
# Deterministic ecological outcomes combining phylogenetic clade signal, study-level
# shifts, within-study observation heterogeneity, and a positive temperature slope
yi = [
    0.37, 0.61, 0.54,  0.27, 0.19, 0.38, -0.11, 0.12, 0.07,  0.24, 0.18, 0.44,
    0.31, 0.54, 0.63,  0.73, 0.66, 0.79,  0.28, 0.04, 0.58,  0.38, 0.38, 0.70,
]

# 1. Meta-regression ignoring clustering & phylogeny (baseline)
mr = fit_meta_regression(yi, vi, temp_z; method = :REML, hksj = true, moderator_names = ["temp_z"])

# 2. Three-level phylogenetic REML meta-analysis (intercept-only and with temperature moderator)
mv_null = fit_multilevel_meta(
    yi, vi, study_clusters;
    phylo_corr = A_phylo, species = obs_species, species_labels = species_names, method = :REML
)
mv_mod = fit_multilevel_meta(
    yi, vi, study_clusters;
    phylo_corr = A_phylo, species = obs_species, species_labels = species_names,
    X = temp_z, moderator_names = ["temp_z"], method = :REML
)

# 3. Pustejovsky & Tipton (2018) CR2 cluster-robust variance + Satterthwaite df
cr_null = robust_variance_cr2(mv_null)
cr_mod = robust_variance_cr2(mv_mod)

md_table(
    ["Model / Estimator", "Intercept μ̂", "SE(μ̂)", "Slope β₁", "SE(β₁)", "df_Satt(β₁)", "p(β₁)"],
    [
        ("Univariate MR (HKSJ)", mr.beta[1], mr.se[1], mr.beta[2], mr.se[2], mr.df, mr.pval[2]),
        ("Phylogenetic rma.mv (model SE)", mv_mod.beta[1], mv_mod.se_beta[1], mv_mod.beta[2], mv_mod.se_beta[2], Inf, mv_mod.pval[2]),
        ("Phylogenetic rma.mv (CR2)", cr_mod.beta[1], cr_mod.se[1], cr_mod.beta[2], cr_mod.se[2], cr_mod.df[2], cr_mod.pval[2]),
    ];
    digits = 4
)
```

| Model / Estimator | Intercept μ̂ | SE(μ̂) | Slope β₁ | SE(β₁) | df_Satt(β₁) | p(β₁) |
|:---|---:|---:|---:|---:|---:|---:|
| Univariate MR (HKSJ) | 0.3796 | 0.0386 | 0.1789 | 0.0465 | 22.0 | 0.0009 |
| Phylogenetic rma.mv (model SE) | 0.3952 | 0.1253 | 0.0957 | 0.0295 | Inf | 0.0012 |
| Phylogenetic rma.mv (CR2) | 0.3952 | 0.2731 | 0.0957 | 0.0216 | 6.2295 | 0.004 |

Notice how `fit_multilevel_meta` partitions total variance across study
clusters (`I²_between` = 14% null, 21.9% moderated), within-study
observations (`I²_within` = 8.7% null, 4.5% moderated), phylogenetic
ancestry (`I²_phylo` = 68.6% null, 61% moderated), and typical sampling
noise (Nakagawa and Santos 2012), while `robust_variance_cr2` computes
small-sample Satterthwaite degrees of freedom (`df_Satt` reported in the
table above) across the 8 study clusters rather than relying on
asymptotic $z$-tests.

``` julia
md_table(
    ["Component", "Null Phylogenetic Model", "Moderated Phylogenetic Model"],
    [
        ("σ²_between (study)", mv_null.sigma2_between, mv_mod.sigma2_between),
        ("σ²_within (observation)", mv_null.sigma2_within, mv_mod.sigma2_within),
        ("σ²_phylo (phylogeny)", mv_null.sigma2_phylo, mv_mod.sigma2_phylo),
        ("Typical sampling v_m", mv_null.typical_v, mv_mod.typical_v),
        ("I²_total (%)", 100.0 * mv_null.I2_total, 100.0 * mv_mod.I2_total),
        ("I²_between (%)", 100.0 * mv_null.I2_between, 100.0 * mv_mod.I2_between),
        ("I²_within (%)", 100.0 * mv_null.I2_within, 100.0 * mv_mod.I2_within),
        ("I²_phylo (%)", 100.0 * mv_null.I2_phylo, 100.0 * mv_mod.I2_phylo),
        ("Phylogenetic heritability H²", mv_null.H2_phylo, mv_mod.H2_phylo),
    ];
    digits = 4
)
```

| Component | Null Phylogenetic Model | Moderated Phylogenetic Model |
|:---|---:|---:|
| σ²_between (study) | 0.0093 | 0.01 |
| σ²_within (observation) | 0.0058 | 0.002 |
| σ²_phylo (phylogeny) | 0.0457 | 0.0278 |
| Typical sampling v_m | 0.0058 | 0.0058 |
| I²_total (%) | 91.3332 | 87.3408 |
| I²_between (%) | 13.9555 | 21.8894 |
| I²_within (%) | 8.7467 | 4.4757 |
| I²_phylo (%) | 68.6309 | 60.9757 |
| Phylogenetic heritability H² | 0.7514 | 0.6981 |

``` julia
labels_part = ["Between\nstudy", "Within\nstudy", "Phylo-\ngenetic", "Sampling\nerror"]
null_shares = 100.0 .* [
    mv_null.I2_between, mv_null.I2_within, mv_null.I2_phylo, 1.0 - mv_null.I2_total,
]
mod_shares = 100.0 .* [
    mv_mod.I2_between, mv_mod.I2_within, mv_mod.I2_phylo, 1.0 - mv_mod.I2_total,
]

p_part = Plots.bar(
    [1, 2, 3, 4] .- 0.18, null_shares;
    bar_width = 0.34, color = :steelblue, label = "Intercept-only",
    xticks = (1:4, labels_part),
    ylabel = "Share of total variance (%)",
    title = "(a) Nakagawa & Santos (2012) Partitioned I²",
    ylims = (0, 100), legend = :topleft
)
Plots.bar!(p_part, [1, 2, 3, 4] .+ 0.18, mod_shares; bar_width = 0.34, color = :darkorange, label = "+ Temperature moderator")

# Panel (b): Interval comparison for grand mean (model-based vs CR2 vs site-level PI)
pi_mv = prediction_interval(mv_null; method = :hts)
ci_labels = ["Model 95% CI", "CR2 Satterthwaite CI", "Site-Level 95% PI"]
lo_vec = [mv_null.ci_lower[1], cr_null.ci_lower[1], pi_mv.lower]
hi_vec = [mv_null.ci_upper[1], cr_null.ci_upper[1], pi_mv.upper]
est_vec = [mv_null.mu, cr_null.beta[1], pi_mv.estimate]

p_ci = Plots.plot(;
    yticks = (1:3, ci_labels),
    xlabel = "Pooled effect (lnRR)",
    title = "(b) Model CI vs CR2 CI vs Site-Level PI",
    ylims = (0.4, 3.6),
    xlims = (minimum(lo_vec) - 0.12, maximum(hi_vec) + 0.12),
    legend = false
)
Plots.vline!(p_ci, [0.0]; color = :gray45, linestyle = :dash, linewidth = 1.2)
cols_ci = [:steelblue, :teal, :firebrick]
for i in 1:3
    Plots.plot!(p_ci, [lo_vec[i], hi_vec[i]], [i, i]; color = cols_ci[i], linewidth = 4.0)
    Plots.scatter!(p_ci, [est_vec[i]], [i]; color = cols_ci[i], markersize = 6)
end

png_figure(Plots.plot(p_part, p_ci; layout = (1, 2), size = (840, 380)))
```

![](02_multilevel_phylogenetic_and_transfer_bias_files/figure-commonmark/cell-4-output-1.png)

## Second-Order Monte Carlo Decoupling (`V` vs `U`) and Proxy-Taxon Credal Transfer

Suppose a conservation planner must parameterize thermal-acclimation
gain for an unstudied coldwater glacial-relict congener (*Salvelinus*
sp., target taxon) using the six-species salmonid synthesis above.

1.  Using `to_mc_node` (`ExpertElicitation.jl`), we separate irreducible
    between-site/lineage variability
    $V \sim \mathcal{N}(0, \hat{\tau}_{\text{total}}^2)$ (dimension 1)
    from reducible epistemic grand-mean uncertainty
    $U \sim \mathcal{N}(\hat{\mu}, \mathrm{SE}^2)$ (dimension 2)
    (Pouillot and Delignette-Muller 2010).
2.  Because coldwater relicts often exhibit lower thermal plasticity
    than temperate congeners, we apply an asymmetric transfer shift
    `shift ∈ [-0.22, +0.05]` and predictive variance inflation `1.35×`
    via `apply_proxy_transfer`.
3.  We project the resulting `ProxyTransferModel` into a
    `DecisionAnalysis.CredalSet` (`transfer_credal_set`) across four
    ecological response regimes (`:harm`, `:marginal`, `:moderate`,
    `:strong`) and evaluate a Γ-maximin conservation decision
    (`DecisionAnalysis.decide(..., GammaMaximin())`) alongside an
    auditable `:proxy_taxon` `ModelProvenance.LiteratureParameter`.

``` julia
# 1. Second-order Monte Carlo V/U decoupling
node_vu = to_mc_node(mv_null; nsv = 300, nsu = 250, rng = Xoshiro(2026))
env_vu = mc_ecdf_envelope(node_vu; probs = collect(range(0.02, 0.98; length = 60)))
summ_vu = mc_summary(node_vu)

# 2. Cross-taxon proxy transfer bias model
ptm = apply_proxy_transfer(
    mv_null, -0.22, 0.05;
    variance_inflation = 1.35,
    source_taxon = "Six-species salmonid synthesis",
    target_taxon = "Salvelinus relict population",
    notes = "Downward thermal plasticity expected in stenothermal glacial relict."
)

# 3. Credal set & Γ-maximin vs optimistic single-prior decision
state_names = [:harm, :marginal, :moderate, :strong]
credal = transfer_credal_set(ptm, [0.0, 0.20, 0.45]; state_labels = state_names, n_grid = 5)

# Three candidate conservation actions: status quo, passive shading, assisted thermal translocation
payoffs = PayoffTable(
    [:status_quo, :riparian_shading, :assisted_translocation],
    state_names,
    [
        40.0  42.0  45.0  48.0;   # status_quo: low variance, modest baseline
        46.0  58.0  66.0  72.0;   # riparian_shading: robust across marginal/moderate regimes
        18.0  45.0  78.0  96.0;   # assisted_translocation: high upside, severe downside under :harm
    ]
)

prob_credal = DecisionProblem(payoffs, credal)
res_gmax = decide(prob_credal, GammaMaximin())
gmax_act = first_choice(res_gmax)
gmax_score = res_gmax.scores[findfirst(==(gmax_act), res_gmax.actions)]

# Single-prior EVPI range across all generating extreme points of the credal set
member_evpis = [evpi(DecisionProblem(payoffs, FiniteBelief(state_names, pt))) for pt in extreme_points(credal)]
gmax_act_now = gmax_score
best_by_state = [maximum(payoffs.Q[:, j]) for j in 1:length(state_names)]
gmax_informed = minimum(sum(pt[j] * best_by_state[j] for j in eachindex(pt)) for pt in extreme_points(credal))
gmax_evpi = gmax_informed - gmax_act_now

# Compare against an optimistic unshifted single-prior belief centered at mv_null.mu
optimistic_ptm = apply_proxy_transfer(mv_null, 0.0, 0.0; variance_inflation = 1.0)
opt_prior = FiniteBelief(state_names, extreme_points(transfer_credal_set(optimistic_ptm, [0.0, 0.20, 0.45]; state_labels = state_names))[1])
res_opt = decide(DecisionProblem(payoffs, opt_prior), MaxExpectedUtility())
opt_act = first_choice(res_opt)
opt_score = res_opt.scores[findfirst(==(opt_act), res_opt.actions)]

lp_proxy = to_literature_parameter(
    ptm, :relict_thermal_gain, "Transferred thermal-acclimation gain", "lnRR",
    ["Nakagawa2012"], "Six-species salmonid synthesis"
)

md_table(
    ["Analysis", "Recommended Action", "Criterion Value", "Notes"],
    [
        ("Naive unshifted single prior (MEU)", opt_act, opt_score, "Ignores transfer shift & variance inflation"),
        ("Proxy-transfer CredalSet (Γ-Maximin)", gmax_act, gmax_score, "$(length(extreme_points(credal))) credal generators"),
        ("Γ-Maximin Robust EVPI", "—", gmax_evpi, "Generator EVPI range [$(fmt(minimum(member_evpis); digits = 2)), $(fmt(maximum(member_evpis); digits = 2))]"),
        ("Provenance grade", lp_proxy.grade, lp_proxy.value, "Envelope [$(fmt(lp_proxy.lower)), $(fmt(lp_proxy.upper))]"),
    ];
    digits = 3
)
```

| Analysis | Recommended Action | Criterion Value | Notes |
|:---|---:|---:|---:|
| Naive unshifted single prior (MEU) | `:assisted_translocation` | 75.732 | Ignores transfer shift & variance inflation |
| Proxy-transfer CredalSet (Γ-Maximin) | `:riparian_shading` | 59.669 | 10 credal generators |
| Γ-Maximin Robust EVPI | — | 8.09 | Generator EVPI range \[3.38, 9.11\] |
| Provenance grade | `:proxy_taxon` | 0.321 | Envelope \[-0.519, 1.161\] |

``` julia
band_poly = Plots.Shape(
    vcat(env_vu.lower, reverse(env_vu.upper)),
    vcat(env_vu.probs, reverse(env_vu.probs))
)
p_vu = Plots.plot(
    band_poly;
    fillcolor = :steelblue, fillalpha = 0.28, linealpha = 0.0,
    label = "95% Epistemic (U) band",
    xlabel = "Site-level effect θ_new (lnRR)",
    ylabel = "Cumulative probability across sites (V)",
    title = "(a) 2D Monte Carlo V/U Envelope",
    ylims = (0.0, 1.02),
    legend = :topleft
)
Plots.plot!(
    p_vu, env_vu.median, env_vu.probs;
    color = :navy, linewidth = 2.4, label = "Median site CDF"
)
Plots.vline!(p_vu, [0.0]; color = :gray45, linestyle = :dash, linewidth = 1.2, label = "")

# Credal lower/upper state probability bounds
pts = extreme_points(credal)
p_lo = [minimum(p[j] for p in pts) for j in 1:4]
p_hi = [maximum(p[j] for p in pts) for j in 1:4]
p_opt_vec = probabilities(opt_prior)

p_cred = Plots.plot(;
    xticks = (1:4, String.(state_names)),
    ylabel = "State probability",
    xlabel = "Ecological response regime",
    title = "(b) Proxy-Transfer Credal Probability Bounds",
    ylims = (0.0, 0.75),
    legend = :topright
)
for j in 1:4
    Plots.plot!(p_cred, [j, j], [p_lo[j], p_hi[j]]; color = :firebrick, linewidth = 6.0, label = j == 1 ? "Credal interval [P̲, P̄]" : "")
end
Plots.scatter!(p_cred, 1:4, p_opt_vec; color = :steelblue, markersize = 6, markershape = :diamond, label = "Naive unshifted prior")

png_figure(Plots.plot(p_vu, p_cred; layout = (1, 2), size = (840, 380)))
```

![](02_multilevel_phylogenetic_and_transfer_bias_files/figure-commonmark/cell-6-output-1.png)

Under an unshifted single prior, the high-upside
`assisted_translocation` action looks attractive; once cross-taxon
downward shift ambiguity and variance inflation are propagated through
`transfer_credal_set`, Γ-maximin shifts decisively toward the robust
hedging action shown in the summary table above, and `robust_evpi`
quantifies the exact value of resolving target-species uncertainty
before irreversible translocation.

```@raw html
<div id="refs" class="references csl-bib-body hanging-indent">
```

```@raw html
<div id="ref-Nakagawa2012" class="csl-entry">
```

Nakagawa, Shinichi, and Eduardo S. A. Santos. 2012. “Methodological
Issues and Advances in Biological Meta-Analysis.” *Evolutionary Ecology*
26 (5): 1253–74. <https://doi.org/10.1007/s10682-012-9555-5>.

```@raw html
</div>
```

```@raw html
<div id="ref-Pouillot2010" class="csl-entry">
```

Pouillot, Régis, and Marie Laure Delignette-Muller. 2010. “Evaluating
Variability and Uncertainty Separately in Microbial Quantitative Risk
Assessment Using Two R Packages.” *International Journal of Food
Microbiology* 142 (3): 330–40.
<https://doi.org/10.1016/j.ijfoodmicro.2010.07.011>.

```@raw html
</div>
```

```@raw html
<div id="ref-Pustejovsky2018" class="csl-entry">
```

Pustejovsky, James E., and Elizabeth Tipton. 2018. “Small-Sample Methods
for Cluster-Robust Variance Estimation and Hypothesis Testing in Fixed
Effects Models.” *Journal of Business & Economic Statistics* 36 (4):
672–83. <https://doi.org/10.1080/07350015.2016.1247004>.

```@raw html
</div>
```

```@raw html
</div>
```
