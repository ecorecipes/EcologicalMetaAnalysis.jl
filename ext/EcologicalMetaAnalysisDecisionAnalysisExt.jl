module EcologicalMetaAnalysisDecisionAnalysisExt

using DecisionAnalysis: DecisionAnalysis, CredalSet, NormalStudy, SampleBelief
using Distributions: Distributions
using EcologicalMetaAnalysis: EcologicalMetaAnalysis, MetaAnalysisResult,
    MetaAnalysisValidationError, MultilevelMetaResult, ProxyTransferModel,
    _predictive_draw_vector
using Random: Random, AbstractRNG, Xoshiro
using Statistics: Statistics

function _predictive_sample_belief(
        res::Union{MetaAnalysisResult, MultilevelMetaResult, ProxyTransferModel},
        param_name::Union{Symbol, AbstractString} = :effect;
        n_draws::Integer = 1000,
        rng::AbstractRNG = Xoshiro(1)
    )::SampleBelief
    nd = Int(n_draws)
    nd >= 1 || throw(MetaAnalysisValidationError("n_draws must be >= 1, got $n_draws"))
    draws = _predictive_draw_vector(res, nd, rng)
    cols = NamedTuple{(Symbol(param_name),)}((draws,))
    return SampleBelief(cols)
end

function _bin_probabilities(
        mu::Float64, sd::Float64, cutpoints::Vector{Float64}
    )::Vector{Float64}
    m = length(cutpoints) + 1
    probs = Vector{Float64}(undef, m)
    if sd <= 0.0
        fill!(probs, 0.0)
        idx = m
        for j in eachindex(cutpoints)
            if mu <= cutpoints[j]
                idx = j
                break
            end
        end
        probs[idx] = 1.0
        return probs
    end
    d = Distributions.Normal(mu, sd)
    prev_c = 0.0
    @inbounds for j in 1:(m - 1)
        c = Distributions.cdf(d, cutpoints[j])
        probs[j] = max(0.0, c - prev_c)
        prev_c = c
    end
    probs[m] = max(0.0, 1.0 - prev_c)
    s = sum(probs)
    if s > 0.0
        probs ./= s
    else
        fill!(probs, 1.0 / m)
    end
    return probs
end

function _transfer_credal_set(
        ptm::ProxyTransferModel,
        thresholds_or_bins::AbstractVector{<:Real};
        state_labels::Union{Nothing, AbstractVector} = nothing,
        n_grid::Integer = 5
    )::CredalSet
    ng = Int(n_grid)
    ng >= 2 || throw(MetaAnalysisValidationError("n_grid must be >= 2, got $n_grid"))
    vals = Float64[Float64(x) for x in thresholds_or_bins]
    isempty(vals) &&
        throw(MetaAnalysisValidationError("thresholds_or_bins must be non-empty"))
    all(isfinite, vals) ||
        throw(MetaAnalysisValidationError("thresholds_or_bins must contain finite numbers"))
    issorted(vals; lt = <=) && all(i -> vals[i] < vals[i + 1], 1:(length(vals) - 1)) ||
        throw(MetaAnalysisValidationError("thresholds_or_bins must be strictly increasing"))

    # If state_labels has length length(vals) - 1, interpret vals as bin edges with outer
    # tails absorbed into the first and last bins (interior cutpoints are vals[2:end-1]).
    # Otherwise interpret vals directly as interior thresholds creating length(vals) + 1 bins.
    use_edges = state_labels !== nothing && length(state_labels) == length(vals) - 1 &&
        length(vals) >= 2
    cutpoints = use_edges ? vals[2:(end - 1)] : vals
    n_states = length(cutpoints) + 1
    labels = if state_labels === nothing
        Symbol[Symbol("bin_", i) for i in 1:n_states]
    else
        length(state_labels) == n_states ||
            throw(
            MetaAnalysisValidationError(
                "state_labels length ($(length(state_labels))) must equal number of states ($n_states)"
            )
        )
        Symbol[Symbol(s) for s in state_labels]
    end

    means = if ptm.predictive_mean_lower == ptm.predictive_mean_upper
        Float64[ptm.predictive_mean_lower]
    else
        collect(range(ptm.predictive_mean_lower, ptm.predictive_mean_upper; length = ng))
    end
    sd_base = sqrt(ptm.se^2 + ptm.tau2)
    sds = abs(ptm.predictive_sd - sd_base) > 1.0e-12 ?
        Float64[sd_base, ptm.predictive_sd] : Float64[ptm.predictive_sd]

    points = Vector{Vector{Float64}}()
    for sd in sds, mu in means
        p = _bin_probabilities(mu, sd, cutpoints)
        if !any(q -> maximum(abs.(q .- p)) <= 1.0e-12, points)
            push!(points, p)
        end
    end
    return CredalSet(labels, points)
end

function _site_calibration_study(
        res::Union{MetaAnalysisResult, MultilevelMetaResult, ProxyTransferModel},
        param_name::Union{Symbol, AbstractString};
        site_sd::Union{Nothing, Real} = nothing,
        n_obs::Integer = 10,
        cost::Real = 0.0
    )::NormalStudy
    n = Int(n_obs)
    n >= 1 || throw(MetaAnalysisValidationError("n_obs must be >= 1, got $n_obs"))
    cf = Float64(cost)
    (isfinite(cf) && cf >= 0.0) ||
        throw(MetaAnalysisValidationError("cost must be finite and nonnegative, got $cost"))
    sd_val = if site_sd !== nothing
        sf = Float64(site_sd)
        (isfinite(sf) && sf > 0.0) ||
            throw(MetaAnalysisValidationError("site_sd must be positive and finite, got $site_sd"))
        sf
    elseif res isa ProxyTransferModel
        res.predictive_sd > 0.0 ? res.predictive_sd : 1.0
    else
        sqrt(Statistics.median(res.vi))
    end
    return NormalStudy(Symbol(param_name); n = n, sd = sd_val)
end

function _site_calibration_study(
        res::Union{MetaAnalysisResult, MultilevelMetaResult, ProxyTransferModel};
        param_name::Union{Symbol, AbstractString} = :effect,
        site_sd::Union{Nothing, Real} = nothing,
        n_obs::Integer = 10,
        cost::Real = 0.0
    )::NormalStudy
    return _site_calibration_study(res, param_name; site_sd, n_obs, cost)
end

end # module EcologicalMetaAnalysisDecisionAnalysisExt
