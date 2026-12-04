@testset "univariate meta-analysis, Q-profile CI, prediction intervals & diagnostics" begin
    # Reference dataset verified against statsmodels 0.15.0 & metafor 5.0.1
    yi = [0.2, 0.5, 0.1, 0.4, 0.6]
    vi = [0.04, 0.09, 0.02, 0.05, 0.06]

    fe = fit_meta_analysis(yi, vi; method = :FE)
    @test fe.tau2 == 0.0
    @test fe.tau == 0.0
    @test fe.mu ≈ 0.27330316742081445 atol = 1.0e-12
    @test fe.se ≈ 0.09024852563942802 atol = 1.0e-12
    @test fe.Q ≈ 4.306938159879335 atol = 1.0e-12
    @test fe.Q_df == 4
    @test fe.I2 ≈ 0.07126597793731371 atol = 1.0e-12
    @test fe.H2 ≈ 1.0767345399698338 atol = 1.0e-12
    @test sum(fe.weights) ≈ 1.0 atol = 1.0e-14

    dl = fit_meta_analysis(yi, vi; method = :DL)
    @test dl.tau2 ≈ 0.003380398671096333 atol = 1.0e-12
    @test dl.mu ≈ 0.28099009551570886 atol = 1.0e-12
    @test dl.se ≈ 0.09489748074629029 atol = 1.0e-12

    dl_hksj = fit_meta_analysis(yi, vi; method = :DL, hksj = true)
    @test dl_hksj.hksj
    @test dl_hksj.df == 4.0
    @test dl_hksj.se ≈ 0.09414615542432837 atol = 1.0e-12
    @test dl_hksj.ci_upper - dl_hksj.ci_lower > dl.ci_upper - dl.ci_lower

    # All 7 estimators on a heterogeneous ecological dataset
    y_het = [-0.15, 0.05, 0.18, 0.24, 0.31, 0.42, 0.55, 0.72, 0.09, 0.38]
    v_het = [0.012, 0.015, 0.008, 0.02, 0.011, 0.018, 0.025, 0.014, 0.009, 0.016]
    fits = Dict(m => fit_meta_analysis(y_het, v_het; method = m) for m in VALID_META_METHODS)
    for (m, r) in fits
        @test r.method === m
        @test r.k == 10
        @test isfinite(r.mu) && isfinite(r.se) && r.se > 0.0
        @test r.ci_lower < r.mu < r.ci_upper
        @test 0.0 <= r.I2 <= 1.0
        @test r.H2 >= 1.0
        @test sum(r.weights) ≈ 1.0 atol = 1.0e-13
        if m !== :FE
            @test r.tau2 > 0.0
            @test r.tau2_ci[1] <= r.tau2 <= r.tau2_ci[2]
        end
    end
    @test fits[:REML].tau2 > fits[:ML].tau2
    @test occursin("MetaAnalysisResult(:REML", sprint(show, fits[:REML]))

    # EffectSizeTable overload
    tbl = escalc(
        :lnRR;
        m1 = [12.0, 14.0, 11.0, 16.0, 13.0],
        sd1 = [2.0, 2.5, 1.8, 3.0, 2.2],
        n1 = [10, 12, 8, 15, 11],
        m2 = [10.0, 10.5, 10.2, 11.0, 10.0],
        sd2 = [1.8, 2.0, 1.9, 2.4, 2.0],
        n2 = [10, 12, 8, 15, 11]
    )
    r_tbl = fit_meta_analysis(tbl; method = :REML)
    @test r_tbl.k == 5
    @test r_tbl.mu > 0.0

    # Site-level prediction interval must be wider than grand-mean CI when tau2 > 0
    reml = fits[:REML]
    pi_hts = prediction_interval(reml; level = 0.95, method = :hts)
    pi_mf = prediction_interval(reml; level = 0.95, method = :metafor)
    pi_n = prediction_interval(reml; level = 0.95, method = :normal)
    @test pi_hts.se_pred ≈ sqrt(reml.se^2 + reml.tau2) atol = 1.0e-14
    @test pi_hts.df == 8.0
    @test pi_hts.upper - pi_hts.lower > pi_mf.upper - pi_mf.lower
    @test pi_mf.lower ≈ pi_n.lower atol = 1.0e-14
    @test pi_hts.upper - pi_hts.lower > reml.ci_upper - reml.ci_lower
    @test occursin("PredictionInterval(", sprint(show, pi_hts))

    # Homogeneous data edge case: tau2 = 0 cleanly
    y_hom = [0.2, 0.21, 0.19, 0.2, 0.205]
    v_hom = fill(0.05, 5)
    r_hom = fit_meta_analysis(y_hom, v_hom; method = :REML)
    @test r_hom.tau2 == 0.0
    @test r_hom.I2 == 0.0
    @test r_hom.tau2_ci[1] == 0.0

    # Leave-one-out & influence diagnostics (and Tables.jl compliance)
    l1o = leave_one_out(reml)
    @test length(l1o) == 10
    @test Tables.istable(typeof(l1o))
    @test length(Tables.rows(l1o)) == 10
    @test Tables.columns(l1o).mu == l1o.mu
    @test occursin("LeaveOneOutResult(", sprint(show, l1o))

    inf = influence_diagnostics(reml)
    @test length(inf) == 10
    @test Tables.istable(typeof(inf))
    @test length(Tables.rows(inf)) == 10
    @test sum(inf.hat) ≈ 1.0 atol = 1.0e-13
    @test all(>=(0.0), inf.cook_d)
    @test all(>=(0.0), inf.baujat_x)
    @test all(>=(0.0), inf.baujat_y)
    @test occursin("InfluenceDiagnostics(", sprint(show, inf))

    # Validation errors
    @test_throws MetaAnalysisValidationError fit_meta_analysis([0.1, 0.2], [0.0, 0.1])
    @test_throws MetaAnalysisValidationError fit_meta_analysis([0.1, 0.2], [0.1]; method = :REML)
    @test_throws MetaAnalysisValidationError fit_meta_analysis([0.1], [0.1]; hksj = true)
    @test_throws MetaAnalysisValidationError fit_meta_analysis([0.1, 0.2], [0.1, 0.2]; method = :BOGUS)
end
