@testset "effect-size engine (escalc & geary_check)" begin
    # 1. :lnRR (Hedges 1999) and :lnRR_lajeunesse (Lajeunesse 2015)
    m1 = [12.0, 15.0]
    sd1 = [2.0, 3.0]
    n1 = [10, 12]
    m2 = [10.0, 11.0]
    sd2 = [1.5, 2.5]
    n2 = [10, 12]

    t_rr = escalc(:lnRR; m1, sd1, n1, m2, sd2, n2, study_labels = ["S1", "S2"])
    @test t_rr isa EffectSizeTable
    @test length(t_rr) == 2
    @test !isempty(t_rr)
    @test t_rr.measure === :lnRR
    @test t_rr.yi[1] ≈ log(12.0 / 10.0) atol = 1.0e-14
    @test t_rr.vi[1] ≈ 4.0 / (10.0 * 144.0) + 2.25 / (10.0 * 100.0) atol = 1.0e-14
    @test t_rr.sei == sqrt.(t_rr.vi)
    @test t_rr.study_labels == ["S1", "S2"]
    @test t_rr == escalc(:lnRR; m1, sd1, n1, m2, sd2, n2, study_labels = ["S1", "S2"])
    @test hash(t_rr) == hash(escalc(:lnRR; m1, sd1, n1, m2, sd2, n2, study_labels = ["S1", "S2"]))
    @test occursin("EffectSizeTable(:lnRR", sprint(show, t_rr))

    # Tables.jl interface
    @test Tables.istable(typeof(t_rr))
    @test Tables.rowaccess(typeof(t_rr))
    @test Tables.columnaccess(typeof(t_rr))
    sch = Tables.schema(t_rr)
    @test sch.names == (:study, :yi, :vi, :sei, :measure)
    cols = Tables.columns(t_rr)
    @test cols.study == ["S1", "S2"]
    @test cols.yi == t_rr.yi
    rows = Tables.rows(t_rr)
    @test length(rows) == 2
    @test rows[1].study == "S1"
    @test rows[1].yi == t_rr.yi[1]

    # Lajeunesse 2015 small-sample bias correction (exact match to metafor 5.0 ROM)
    t_laj = escalc(:lnRR_lajeunesse; m1, sd1, n1, m2, sd2, n2)
    c1 = 4.0 / (10.0 * 144.0)
    c2 = 2.25 / (10.0 * 100.0)
    @test t_laj.yi[1] ≈ log(12.0 / 10.0) + 0.5 * (c1 - c2) atol = 1.0e-14
    @test t_laj.yi[1] ≈ 0.182585445683 atol = 1.0e-11
    @test t_laj.vi[1] ≈ c1 + c2 + 0.5 * (c1^2 + c2^2) atol = 1.0e-14
    t_laj_ls = escalc(:lnRR_lajeunesse; m1, sd1, n1, m2, sd2, n2, vtype = :LS)
    @test t_laj_ls.vi[1] ≈ 0.005027777778 atol = 1.0e-11

    # Geary's normality check
    gc1 = geary_check(m1, sd1, n1)
    @test gc1 isa GearyCheckResult
    @test gc1.method === :lajeunesse
    @test all(gc1.passed)
    @test isempty(gc1.failing_indices)
    @test gc1.pass_rate == 1.0
    @test occursin("GearyCheckResult(:lajeunesse", sprint(show, gc1))

    gc_low = geary_check([1.0, 12.0], [2.0, 2.0], [4, 10], [1.0, 10.0], [2.0, 1.5], [4, 10])
    @test gc_low.failing_indices == [1]
    @test gc_low.pass_rate == 0.5
    gc_h = geary_check([1.0, 12.0], [2.0, 2.0], [4, 10]; method = :hedges)
    @test gc_h.scores[1] ≈ (1.0 / 2.0) * sqrt(4.0) atol = 1.0e-14

    # 2. :hedges_g (exact J(df), UB and LS variance) & :cohens_d
    t_g_ub = escalc(:hedges_g; m1, sd1, n1, m2, sd2, n2)
    t_g_ls = escalc(:hedges_g; m1, sd1, n1, m2, sd2, n2, vtype = :LS)
    @test t_g_ub.yi[1] ≈ 1.083453252044067 atol = 1.0e-12
    @test t_g_ub.vi[1] ≈ 0.236093171587 atol = 1.0e-10
    @test t_g_ls.vi[1] ≈ 0.229346773734 atol = 1.0e-10

    t_d = escalc(:cohens_d; m1, sd1, n1, m2, sd2, n2)
    sp1 = sqrt((9.0 * 4.0 + 9.0 * 2.25) / 18.0)
    d1 = 2.0 / sp1
    @test t_d.yi[1] ≈ d1 atol = 1.0e-14
    @test t_d.vi[1] ≈ 0.2 + d1^2 / 40.0 atol = 1.0e-14
    @test abs(t_g_ub.yi[1]) < abs(t_d.yi[1])

    # 3. :fishers_z and z_to_r
    t_z = escalc(:fishers_z; r = [0.3, -0.5], n = [25, 40])
    @test t_z.yi[1] ≈ atanh(0.3) atol = 1.0e-14
    @test t_z.vi[1] ≈ 1.0 / 22.0 atol = 1.0e-14
    @test z_to_r(t_z.yi[1]) ≈ 0.3 atol = 1.0e-14
    @test z_to_r(t_z.yi) ≈ [0.3, -0.5] atol = 1.0e-14

    # 4. :log_or and :log_rr (including continuity correction)
    t_or = escalc(:log_or; a = [10, 5], b = [20, 15], c = [5, 8], d = [25, 12])
    @test t_or.yi[1] ≈ log((10.0 * 25.0) / (20.0 * 5.0)) atol = 1.0e-14
    @test t_or.vi[1] ≈ 0.1 + 0.05 + 0.2 + 0.04 atol = 1.0e-14

    t_or0 = escalc(:log_or; a = [0, 5], b = [20, 15], c = [5, 8], d = [25, 12])
    @test t_or0.yi[1] ≈ log((0.5 * 25.5) / (20.5 * 5.5)) atol = 1.0e-14
    @test t_or0.yi[2] ≈ t_or.yi[2] atol = 1.0e-14

    t_rr2 = escalc(:log_rr; a = [10, 5], b = [20, 15], c = [5, 8], d = [25, 12])
    @test t_rr2.yi[1] ≈ log((10.0 / 30.0) / (5.0 / 30.0)) atol = 1.0e-14
    @test t_rr2.vi[1] ≈ 1.0 / 10.0 - 1.0 / 30.0 + 1.0 / 5.0 - 1.0 / 30.0 atol = 1.0e-14

    # 5. :raw_mean, :raw_diff, :logit_prop
    t_mn = escalc(:raw_mean; m = [5.0, 6.2], sd = [1.1, 1.4], n = [15, 20])
    @test t_mn.yi == [5.0, 6.2]
    @test t_mn.vi ≈ [1.21 / 15.0, 1.96 / 20.0] atol = 1.0e-14

    t_md = escalc(:raw_diff; m1, sd1, n1, m2, sd2, n2)
    @test t_md.yi == [2.0, 4.0]
    @test t_md.vi ≈ [0.625, 9.0 / 12.0 + 6.25 / 12.0] atol = 1.0e-14

    t_pl = escalc(:logit_prop; x = [8, 3], n = [20, 15])
    @test t_pl.yi[1] ≈ log(8.0 / 12.0) atol = 1.0e-14
    @test t_pl.vi[1] ≈ 1.0 / 8.0 + 1.0 / 12.0 atol = 1.0e-14
    t_pl0 = escalc(:logit_prop; x = [0, 15], n = [20, 15])
    @test all(isfinite, t_pl0.yi) && all(isfinite, t_pl0.vi)

    # 6. Validation errors
    @test_throws MetaAnalysisValidationError escalc(:unknown_measure; m1, sd1, n1, m2, sd2, n2)
    @test_throws MetaAnalysisValidationError escalc(:lnRR; m1 = [-1.0], sd1 = [1.0], n1 = [5], m2 = [1.0], sd2 = [1.0], n2 = [5])
    @test_throws MetaAnalysisValidationError escalc(:fishers_z; r = [1.0], n = [10])
    @test_throws MetaAnalysisValidationError escalc(:fishers_z; r = [0.2], n = [3])
    @test_throws MetaAnalysisValidationError escalc(:hedges_g; m1 = [1.0], sd1 = [1.0], n1 = [2], m2 = [1.0], sd2 = [1.0], n2 = [2])
end
