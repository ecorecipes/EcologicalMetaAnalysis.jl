using JET: JET

@testset "JET static analysis" begin
    JET.test_package(
        EcologicalMetaAnalysis;
        target_modules = (EcologicalMetaAnalysis,),
        toplevel_logger = nothing
    )
end
