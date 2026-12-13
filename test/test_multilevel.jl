@testset "meta-regression, multilevel/phylogenetic REML, and CR2 cluster-robust variance" begin
    # 1. Meta-regression recovers true moderator slope and reduces tau2
    rng = Xoshiro(2026)
    k = 24
    x1 = collect(range(-2.0, 2.0; length = k))
    x2 = Float64[isodd(i) ? 1.0 : 0.0 for i in 1:k]
    vi = fill(0.015, k)
    yi = 0.2 .+ 0.35 .* x1 .- 0.15 .* x2 .+ sqrt.(vi .+ 0.02) .* randn(rng, k)
    X = hcat(x1, x2)

    mr = fit_meta_regression(yi, vi, X; method = :REML, moderator_names = ["temp", "disturbed"])
    @test mr isa MetaRegressionResult
    @test mr.p == 3
    @test mr.has_intercept
    @test mr.moderator_names == ["intercept", "temp", "disturbed"]
    @test mr.QM > 0.0
    @test mr.QM_df == 2
    @test mr.QM_pval < 0.01
    @test 0.0 < mr.R2 <= 1.0
    @test abs(mr.beta[2] - 0.35) < 0.15
    @test occursin("MetaRegressionResult(:REML", sprint(show, mr))

    # Auto-detect intercept when already present
    mr_same = fit_meta_regression(yi, vi, hcat(ones(k), X); method = :REML)
    @test mr_same.beta ≈ mr.beta atol = 1.0e-12
    @test mr_same.tau2 ≈ mr.tau2 atol = 1.0e-12

    # All methods + HKSJ
    for m in VALID_META_METHODS
        r_m = fit_meta_regression(yi, vi, X; method = m)
        @test length(r_m.beta) == 3
        @test all(isfinite, r_m.se)
    end
    mr_hk = fit_meta_regression(yi, vi, X; method = :REML, hksj = true)
    @test mr_hk.hksj
    @test mr_hk.df == Float64(k - 3)

    # 2. Multilevel meta-analysis (3-level cluster + within) & Nakagawa-Santos I2
    clusters = repeat(1:8; inner = 3)
    vi_ml = fill(0.01, 24)
    u_cl = 0.35 .* randn(rng, 8)
    yi_ml = Float64[0.25 + u_cl[clusters[i]] + 0.15 * randn(rng) + sqrt(vi_ml[i]) * randn(rng) for i in 1:24]

    mv = fit_multilevel_meta(yi_ml, vi_ml, clusters; method = :REML)
    @test mv isa MultilevelMetaResult
    @test mv.n_clusters == 8
    @test mv.sigma2_between >= 0.0
    @test mv.sigma2_within >= 0.0
    @test mv.sigma2_phylo == 0.0
    @test mv.I2_total ≈ mv.I2_between + mv.I2_within + mv.I2_phylo atol = 1.0e-14
    @test 0.0 <= mv.I2_total <= 1.0
    @test mv.H2_phylo == 0.0
    @test occursin("MultilevelMetaResult(:REML", sprint(show, mv))

    pi_mv = prediction_interval(mv)
    @test pi_mv.se_pred ≈ sqrt(mv.se^2 + mv.tau2_total) atol = 1.0e-14
    @test pi_mv.upper - pi_mv.lower > mv.ci_upper[1] - mv.ci_lower[1]

    # 3. Phylogenetic multilevel meta-analysis (verified against R metafor::rma.mv)
    A = [
        1.0 0.7 0.3 0.2
        0.7 1.0 0.3 0.2
        0.3 0.3 1.0 0.6
        0.2 0.2 0.6 1.0
    ]
    y_ph = [0.1, 0.25, 0.4, 0.35, 0.6, 0.55, 0.8, 0.75]
    v_ph = [0.02, 0.03, 0.015, 0.025, 0.02, 0.018, 0.03, 0.022]
    cl_ph = ["s1", "s1", "s2", "s2", "s3", "s3", "s4", "s4"]
    sp_ph = ["sp1", "sp1", "sp2", "sp2", "sp3", "sp3", "sp4", "sp4"]
    mv_ph = fit_multilevel_meta(
        y_ph, v_ph, cl_ph;
        phylo_corr = A, species = sp_ph, species_labels = ["sp1", "sp2", "sp3", "sp4"],
        method = :REML
    )
    # Exact numerical parity vs CRAN metafor 5.0.1 rma.mv output captured earlier
    @test mv_ph.mu ≈ 0.4861484 atol = 1.0e-5
    @test mv_ph.se ≈ 0.1993408 atol = 1.0e-5
    @test mv_ph.sigma2_phylo ≈ 0.06908381 atol = 1.0e-5
    @test mv_ph.sigma2_between < 1.0e-6
    @test mv_ph.sigma2_within < 1.0e-6
    @test mv_ph.loglik ≈ 2.954933 atol = 1.0e-5
    @test mv_ph.I2_phylo > 0.5
    @test mv_ph.H2_phylo ≈ 1.0 atol = 1.0e-4

    # 4. CR2 cluster-robust variance + Satterthwaite df on all 3 model types
    cr_mv = robust_variance_cr2(mv)
    @test cr_mv isa ClusterRobustResult
    @test cr_mv.n_clusters == 8
    @test cr_mv.se[1] > 0.0
    @test 1.0 <= cr_mv.df[1] <= 8.0
    @test cr_mv.ci_lower[1] < cr_mv.beta[1] < cr_mv.ci_upper[1]
    @test occursin("ClusterRobustResult(CR2", sprint(show, cr_mv))

    uni_cl = fit_meta_analysis(yi_ml, vi_ml; method = :REML)
    cr_uni = robust_variance_cr2(uni_cl, clusters)
    @test cr_uni.n_clusters == 8
    @test cr_uni.se[1] > 0.0

    cr_mr = robust_variance_cr2(mr, clusters)
    @test length(cr_mr.se) == 3
    @test length(cr_mr.df) == 3
    @test all(>(0.0), cr_mr.se)
    @test all(>(0.0), cr_mr.df)

    # Exact analytical CR2 fixture (ORG-013):
    # G singleton clusters with equal sampling variance v0 -> equal weights w_g,
    # hat value H_gg = 1/G, Bell-McCaffrey adjustment A_g = (1 - 1/G)^(-1/2),
    # so Var_CR2(mu_hat) = (1 / (G*(G-1))) * sum((y_g - ybar)^2) = var(y)/G
    # and Satterthwaite df = G - 1.
    y_bal = [0.2, 0.5, 0.9, 1.1, 1.6, 2.0, 2.3, 2.6]
    v_bal = fill(0.04, length(y_bal))
    cl_bal = collect(1:length(y_bal))
    fit_bal = fit_meta_analysis(y_bal, v_bal; method = :FE)
    cr_bal = robust_variance_cr2(fit_bal, cl_bal)
    expected_se = sqrt(sum((y_bal .- sum(y_bal) / length(y_bal)) .^ 2) / (length(y_bal) * (length(y_bal) - 1)))
    @test isapprox(cr_bal.se[1], expected_se; rtol = 1.0e-10)
    @test isapprox(cr_bal.df[1], length(y_bal) - 1; rtol = 1.0e-10)

    # Validation errors
    @test_throws MetaAnalysisValidationError fit_multilevel_meta(y_ph, v_ph, cl_ph; phylo_corr = [1.0 2.0; 2.0 1.0], species = ones(Int, 8))
    @test_throws MetaAnalysisValidationError robust_variance_cr2(uni_cl, ones(Int, 24))
end
