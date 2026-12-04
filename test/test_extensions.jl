@testset "ModelProvenance, EcologicalInterfaces, and weak-dependency extensions" begin
    rng = Xoshiro(99)
    yi = [-0.05, 0.12, 0.18, 0.25, 0.34, 0.41, 0.52, 0.6, 0.21, 0.3]
    vi = [0.01, 0.012, 0.008, 0.015, 0.011, 0.014, 0.018, 0.016, 0.009, 0.013]
    res = fit_meta_analysis(yi, vi; method = :REML)
    pi_res = prediction_interval(res)
    ptm = apply_proxy_transfer(
        res, -0.15, 0.1;
        variance_inflation = 1.4,
        source_taxon = "Fraxinus excelsior",
        target_taxon = "Fraxinus angustifolia"
    )

    # 1. ModelProvenance.LiteratureParameter bridge
    lp_pi = to_literature_parameter(
        res, :lnRR_biomass, "CO2 biomass log response ratio", "dimensionless",
        ["Curtis1998"], "Woody plants"; use_prediction_interval = true
    )
    @test lp_pi isa ModelProvenance.LiteratureParameter
    @test lp_pi.grade === :meta_analysis
    @test lp_pi.uncertainty_axis === :mixed
    @test lp_pi.value == res.mu
    @test lp_pi.lower ≈ pi_res.lower atol = 1.0e-14
    @test lp_pi.upper ≈ pi_res.upper atol = 1.0e-14

    lp_ci = to_literature_parameter(
        res, :lnRR_mean, "Grand mean lnRR", "dimensionless",
        "Curtis1998", "Woody plants"; use_prediction_interval = false
    )
    @test lp_ci.lower ≈ res.ci_lower atol = 1.0e-14
    @test lp_ci.upper ≈ res.ci_upper atol = 1.0e-14
    @test lp_pi.upper - lp_pi.lower > lp_ci.upper - lp_ci.lower

    lp_proxy = to_literature_parameter(
        ptm, :lnRR_proxy, "Transferred biomass response", "dimensionless",
        ["Curtis1998"], "Fraxinus excelsior"
    )
    @test lp_proxy.grade === :proxy_taxon
    @test lp_proxy.uncertainty_axis === :mixed
    @test lp_proxy.lower ≈ ptm.interval_lower atol = 1.0e-14
    @test lp_proxy.upper ≈ ptm.interval_upper atol = 1.0e-14
    @test occursin("Fraxinus excelsior -> Fraxinus angustifolia", lp_proxy.transfer_bias_note)

    # 2. EcologicalInterfaces parameter_draws / draw_weights
    draws_nt = EcologicalInterfaces.parameter_draws(res; n_draws = 4000, parameter = :theta, rng = Xoshiro(7))
    w_draws = EcologicalInterfaces.draw_weights(res; n_draws = 4000)
    @test length(draws_nt.theta) == 4000
    @test sum(w_draws) ≈ 1.0 atol = 1.0e-13
    @test abs(mean(draws_nt.theta) - res.mu) < 0.02
    # Must match site-level predictive SD sqrt(se^2 + tau2), NOT grand-mean SE!
    @test abs(std(draws_nt.theta) - sqrt(res.se^2 + res.tau2)) < 0.02
    @test std(draws_nt.theta) > 2.0 * res.se

    # 3. DecisionAnalysis extension
    sb = predictive_sample_belief(res, :effect; n_draws = 5000, rng = Xoshiro(11))
    @test sb isa DecisionAnalysis.SampleBelief
    @test length(sb) == 5000
    @test abs(mean(sb.draws.effect) - res.mu) < 0.02
    @test abs(std(sb.draws.effect) - sqrt(res.se^2 + res.tau2)) < 0.02

    cs = transfer_credal_set(ptm, [0.0, 0.25, 0.5]; state_labels = [:harm, :small, :moderate, :large])
    @test cs isa DecisionAnalysis.CredalSet
    @test DecisionAnalysis.state_labels(cs) == [:harm, :small, :moderate, :large]
    @test length(DecisionAnalysis.extreme_points(cs)) >= 2
    for pt in DecisionAnalysis.extreme_points(cs)
        @test sum(pt) ≈ 1.0 atol = 1.0e-12
        @test all(>=(0.0), pt)
    end

    study = site_calibration_study(res; site_sd = 0.2, n_obs = 15, cost = 5.0)
    @test study isa DecisionAnalysis.NormalStudy
    @test study.n == 15
    @test study.sd == 0.2
    study_named = site_calibration_study(res, :effect; n_obs = 20, cost = 2.0)
    @test study_named isa DecisionAnalysis.NormalStudy
    @test study_named.parameter === :effect
    @test study_named.n == 20
    @test study_named.sd ≈ sqrt(median(res.vi)) atol = 1.0e-14

    # 4. ExpertElicitation extension (2D Monte Carlo V/U separation)
    node = to_mc_node(res; nsv = 400, nsu = 400, rng = Xoshiro(13))
    @test node isa ExpertElicitation.MCNode{Float64}
    @test ExpertElicitation.mc_type(node) === :VU
    @test ExpertElicitation.mc_dims(node) == (400, 400, 1)
    # Within-column variance ≈ tau2 (between-site variability V)
    within_vars = [var(view(node.data, :, j, 1)) for j in 1:400]
    @test abs(mean(within_vars) - res.tau2) < 0.005
    # Across-column variance of column means ≈ se^2 + tau2/nsv (epistemic uncertainty U)
    col_means = [mean(view(node.data, :, j, 1)) for j in 1:400]
    @test abs(var(col_means) - (res.se^2 + res.tau2 / 400)) < 0.002

    node_ptm = to_mc_node(ptm; nsv = 50, nsu = 50, rng = Xoshiro(17))
    @test ExpertElicitation.mc_type(node_ptm) === :VU
    @test ExpertElicitation.mc_dims(node_ptm) == (50, 50, 1)

    # 5. ResilienceCore extension
    ev = meta_derivation_event(res, :lnRR_biomass)
    @test ev isa ResilienceCore.DerivationEvent
    @test ev.kind === :parameterize
    @test ev.target === :lnRR_biomass
    @test ev.verification === :checked_runtime
    @test ev.witness[:tau2] == res.tau2
    @test ev.error_bound ≈ pi_res.se_pred atol = 1.0e-14

    ev_ptm = meta_derivation_event(ptm, :lnRR_proxy)
    @test ev_ptm.verification === :heuristic
    @test ev_ptm.witness[:target_taxon] == "Fraxinus angustifolia"

    # Also test MultilevelMetaResult across all bridges
    clusters = ["c1", "c1", "c2", "c2", "c3", "c3", "c4", "c4", "c5", "c5"]
    mv = fit_multilevel_meta(yi, vi, clusters; method = :REML)
    lp_mv = to_literature_parameter(mv, :mv_eff, "Multilevel effect", "lnRR", ["K2011"], "Sites")
    @test lp_mv.grade === :meta_analysis
    @test predictive_sample_belief(mv, :mv_eff; n_draws = 100) isa DecisionAnalysis.SampleBelief
    @test to_mc_node(mv; nsv = 20, nsu = 20) isa ExpertElicitation.MCNode{Float64}
    @test meta_derivation_event(mv, :mv_eff) isa ResilienceCore.DerivationEvent
end
