using EcologicalInterfaces
using EcologicalMetaAnalysis
using LinearAlgebra
using ModelProvenance
using Random
using Statistics
using Tables
using Test

@testset "EcologicalMetaAnalysis" begin
    # Must run BEFORE loading weak-dependency companion packages so
    # MissingMetaExtensionError stubs are genuinely exercised.
    include("test_extension_stubs.jl")

    using DecisionAnalysis: DecisionAnalysis
    using ExpertElicitation: ExpertElicitation
    using ResilienceCore: ResilienceCore

    include("test_effect_sizes.jl")
    include("test_random_effects.jl")
    include("test_multilevel.jl")
    include("test_bias_and_transfer.jl")
    include("test_extensions.jl")
    include("test_docstrings.jl")
    include("test_aqua.jl")
    include("test_jet.jl")
end
