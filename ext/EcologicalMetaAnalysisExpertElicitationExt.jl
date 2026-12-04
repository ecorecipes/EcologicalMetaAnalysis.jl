module EcologicalMetaAnalysisExpertElicitationExt

using EcologicalMetaAnalysis: EcologicalMetaAnalysis, MetaAnalysisResult,
    MetaAnalysisValidationError, MultilevelMetaResult, ProxyTransferModel
using ExpertElicitation: ExpertElicitation, MCNode
using Random: Random, AbstractRNG, Xoshiro

function _to_mc_node(
        res::Union{MetaAnalysisResult, MultilevelMetaResult};
        nsv::Integer = 100,
        nsu::Integer = 100,
        rng::AbstractRNG = Xoshiro(1)
    )::MCNode{Float64}
    nv = Int(nsv)
    nu = Int(nsu)
    (nv >= 1 && nu >= 1) ||
        throw(MetaAnalysisValidationError("nsv and nsu must both be >= 1, got ($nsv, $nsu)"))
    tau = res isa MetaAnalysisResult ? res.tau : sqrt(res.tau2_total)
    # Dimension 2 (U): parameter estimation uncertainty mu_u ~ N(mu, se^2)
    # Dimension 1 (V): between-site variability v_{i,j} ~ N(0, tau^2)
    data = Array{Float64, 3}(undef, nv, nu, 1)
    @inbounds for j in 1:nu
        mu_u = res.mu + res.se * randn(rng)
        for i in 1:nv
            data[i, j, 1] = mu_u + tau * randn(rng)
        end
    end
    node_type = (nv == 1 && nu == 1) ? :zero : (nv == 1 ? :U : (nu == 1 ? :V : :VU))
    return MCNode{Float64}(data, node_type)
end

function _to_mc_node(
        ptm::ProxyTransferModel;
        nsv::Integer = 100,
        nsu::Integer = 100,
        rng::AbstractRNG = Xoshiro(1)
    )::MCNode{Float64}
    nv = Int(nsv)
    nu = Int(nsu)
    (nv >= 1 && nu >= 1) ||
        throw(MetaAnalysisValidationError("nsv and nsu must both be >= 1, got ($nsv, $nsu)"))
    span = ptm.shift_upper - ptm.shift_lower
    se_eff = sqrt(ptm.variance_inflation) * ptm.se
    tau_eff = sqrt(ptm.variance_inflation * ptm.tau2)
    data = Array{Float64, 3}(undef, nv, nu, 1)
    @inbounds for j in 1:nu
        shift_u = ptm.shift_lower + span * rand(rng)
        mu_u = ptm.mu + shift_u + se_eff * randn(rng)
        for i in 1:nv
            data[i, j, 1] = mu_u + tau_eff * randn(rng)
        end
    end
    node_type = (nv == 1 && nu == 1) ? :zero : (nv == 1 ? :U : (nu == 1 ? :V : :VU))
    return MCNode{Float64}(data, node_type)
end

end # module EcologicalMetaAnalysisExpertElicitationExt
