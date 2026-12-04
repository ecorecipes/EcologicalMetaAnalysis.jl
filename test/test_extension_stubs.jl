@testset "weak-dependency extension stubs (unloaded)" begin
    res = fit_meta_analysis([0.1, 0.3, 0.5, 0.2], [0.02, 0.03, 0.04, 0.025]; method = :REML)
    ptm = apply_proxy_transfer(res, -0.1, 0.15; variance_inflation = 1.25)

    for (fn, pkg, thunk) in (
            (:predictive_sample_belief, :DecisionAnalysis, () -> predictive_sample_belief(res, :r)),
            (:transfer_credal_set, :DecisionAnalysis, () -> transfer_credal_set(ptm, [0.0, 0.3])),
            (:site_calibration_study, :DecisionAnalysis, () -> site_calibration_study(res; site_sd = 0.2, n_obs = 5)),
            (:to_mc_node, :ExpertElicitation, () -> to_mc_node(res; nsv = 10, nsu = 10)),
            (:meta_derivation_event, :ResilienceCore, () -> meta_derivation_event(res, :theta)),
        )
        err = try
            thunk()
            nothing
        catch e
            e
        end
        @test err isa MissingMetaExtensionError
        @test err isa EcologicalMetaAnalysisError
        @test err.func === fn
        @test err.pkg === pkg
        msg = sprint(showerror, err)
        @test occursin(String(fn), msg)
        @test occursin(String(pkg), msg)
    end
end
