@testset "proxy transfer bias, publication bias, selection models & replication triage" begin
    # 1. ProxyTransferModel
    res = fit_meta_analysis(
        [0.12, 0.25, 0.31, 0.18, 0.42, 0.29, 0.22, 0.37],
        [0.01, 0.015, 0.012, 0.02, 0.018, 0.011, 0.016, 0.014];
        method = :REML
    )
    pi_base = prediction_interval(res)
    ptm = apply_proxy_transfer(
        res, -0.15, 0.05;
        variance_inflation = 1.5,
        source_taxon = "Salmo trutta",
        target_taxon = "Salmo salar"
    )
    @test ptm isa ProxyTransferModel
    @test ptm.predictive_mean_lower ≈ res.mu - 0.15 atol = 1.0e-14
    @test ptm.predictive_mean_upper ≈ res.mu + 0.05 atol = 1.0e-14
    @test ptm.predictive_sd ≈ sqrt(1.5 * (res.se^2 + res.tau2)) atol = 1.0e-14
    @test ptm.interval_lower < pi_base.lower
    @test ptm.interval_upper > pi_base.upper
    @test occursin("ProxyTransferModel(Salmo trutta -> Salmo salar", sprint(show, ptm))
    @test_throws MetaAnalysisValidationError apply_proxy_transfer(res, 0.2, -0.1)
    @test_throws MetaAnalysisValidationError apply_proxy_transfer(res, -0.1, 0.1; variance_inflation = 0.0)

    # 2. Publication bias suite on a synthetic asymmetric dataset (small-study effects)
    sei = [0.05, 0.06, 0.07, 0.08, 0.1, 0.12, 0.15, 0.18, 0.22, 0.26, 0.3, 0.35]
    vi = sei .^ 2
    yi = 0.15 .+ 1.8 .* sei .+ [0.02, -0.01, 0.03, -0.02, 0.01, 0.04, -0.03, 0.02, 0.05, -0.02, 0.04, 0.06]
    fit_asym = fit_meta_analysis(yi, vi; method = :REML)

    eg = egger_test(fit_asym)
    @test eg isa EggerTestResult
    @test eg.df == 10
    @test eg.slope > 1.0
    @test eg.pval < 0.01
    @test eg.intercept < fit_asym.mu
    @test occursin("EggerTestResult(", sprint(show, eg))

    bg = begg_rank_test(fit_asym)
    @test bg isa BeggRankTestResult
    @test bg.tau > 0.3
    @test bg.pval < 0.1
    @test occursin("BeggRankTestResult(", sprint(show, bg))

    tf_l0 = trim_and_fill(fit_asym; estimator = :L0)
    tf_r0 = trim_and_fill(fit_asym; estimator = :R0)
    @test tf_l0 isa TrimAndFillResult
    @test tf_l0.side === :left
    @test tf_l0.k0 > 0
    @test tf_l0.adjusted.mu < fit_asym.mu
    @test tf_l0.adjusted.k == fit_asym.k + tf_l0.k0
    @test tf_r0.side === :left
    @test tf_r0.adjusted.mu <= fit_asym.mu
    @test occursin("TrimAndFillResult(:L0", sprint(show, tf_l0))

    pp = pet_peese(fit_asym)
    @test pp isa PetPeeseResult
    @test pp.selected in (:PET, :PEESE)
    @test pp.pet_estimate < fit_asym.mu
    @test pp.peese_estimate < fit_asym.mu
    @test occursin("PetPeeseResult(", sprint(show, pp))

    # Vevea-Hedges step selection model
    sm = selection_model(fit_asym; steps = [0.025])
    @test sm isa SelectionModelResult
    @test sm.weights[1] == 1.0
    @test length(sm.weights) == 2
    @test sum(sm.bin_counts) == length(yi)
    @test sm.loglik_adjusted >= sm.loglik_unadjusted - 1.0e-8
    @test sm.lrt_stat >= 0.0
    @test 0.0 <= sm.lrt_pval <= 1.0
    @test occursin("SelectionModelResult(", sprint(show, sm))

    # Multi-step selection model
    sm2 = selection_model(fit_asym; steps = [0.01, 0.05])
    @test length(sm2.weights) == 3
    @test sm2.lrt_df == 2

    # Fail-safe N
    fs_ros = failsafe_n(fit_asym; method = :rosenthal)
    fs_orw = failsafe_n(fit_asym; method = :orwin, target = 0.1)
    @test fs_ros.failsafe_n > 0
    @test fs_orw.failsafe_n > 0
    @test occursin("FailsafeNResult(:rosenthal", sprint(show, fs_ros))

    # 3. Meta-research & replication triage
    # Ioannidis (2005) Table 1 canonical checks:
    # R = 1/1, power = 0.80, alpha = 0.05, u = 0.10 => PPV = (0.8 + 0.02)/(1 + 0.05 - 0.2 + 0.1 - 0.005 + 0.02) = 0.82/0.965 ≈ 0.84974
    @test ioannidis_ppv(1.0, 0.8, 0.05, 0.1) ≈ 0.82 / 0.965 atol = 1.0e-14
    # Unbiased high-prior check: u = 0 => R*power / (R*power + alpha)
    @test ioannidis_ppv(0.1, 0.8, 0.05, 0.0) ≈ 0.08 / (0.08 + 0.05) atol = 1.0e-14
    # Low-power biased exploratory study has PPV < 0.5
    @test ioannidis_ppv(0.1, 0.2, 0.05, 0.3) < 0.25

    # Winner's curse shrinkage
    wc_border = winners_curse_shrinkage(0.21, 0.1; alpha = 0.05)
    @test wc_border isa WinnersCurseResult
    @test wc_border.significant
    @test 0.0 < wc_border.shrunk_estimate < wc_border.observed_estimate
    @test wc_border.inflation_factor > 1.5
    @test wc_border.shrunk_power < wc_border.naive_power
    @test occursin("WinnersCurseResult(", sprint(show, wc_border))

    # Highly significant study experiences negligible shrinkage
    wc_strong = winners_curse_shrinkage(0.8, 0.1; alpha = 0.05)
    @test wc_strong.shrinkage_ratio > 0.99

    # Non-significant study is not shrunk
    wc_ns = winners_curse_shrinkage(0.1, 0.1; alpha = 0.05)
    @test !wc_ns.significant
    @test wc_ns.shrunk_estimate == 0.1

    # Replication power
    rp_hom = replication_power(0.25, 0.1; n_orig = 30, n_rep = 60)
    @test rp_hom isa ReplicationPowerResult
    @test rp_hom.rep_se ≈ 0.1 * sqrt(30 / 60) atol = 1.0e-14
    @test rp_hom.power > 0.9
    @test rp_hom.required_n_ratio_90 > rp_hom.required_n_ratio_80
    @test occursin("ReplicationPowerResult(", sprint(show, rp_hom))

    # Heterogeneity reduces predictive replication power for a strong effect
    rp_het = replication_power(0.25, 0.1; n_orig = 30, n_rep = 60, tau2 = 0.04)
    @test rp_het.power < rp_hom.power
end
