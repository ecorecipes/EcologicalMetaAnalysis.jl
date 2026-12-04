# Exception hierarchy for EcologicalMetaAnalysis.jl.

"""
    EcologicalMetaAnalysisError <: Exception

Abstract base exception for errors raised by `EcologicalMetaAnalysis.jl`.
"""
abstract type EcologicalMetaAnalysisError <: Exception end

"""
    MetaAnalysisValidationError(message::AbstractString) <: EcologicalMetaAnalysisError

Raised when meta-analysis inputs violate statistical or numerical preconditions (such as
non-positive sampling variances, mismatched lengths, insufficient studies, invalid
effect-size measures, or non-positive-definite correlation matrices).
"""
struct MetaAnalysisValidationError <: EcologicalMetaAnalysisError
    message::String
    MetaAnalysisValidationError(msg::AbstractString) = new(String(msg))
end

function Base.showerror(io::IO, err::MetaAnalysisValidationError)
    print(io, "MetaAnalysisValidationError: ", err.message)
    return nothing
end

"""
    MissingMetaExtensionError(func::Symbol, pkg::Symbol) <: EcologicalMetaAnalysisError

Raised when an optional weak-dependency extension entry point `func` is called before the
corresponding package `pkg` (`DecisionAnalysis`, `ExpertElicitation`, or `ResilienceCore`)
has been loaded with `using`.
"""
struct MissingMetaExtensionError <: EcologicalMetaAnalysisError
    func::Symbol
    pkg::Symbol
end

function Base.showerror(io::IO, err::MissingMetaExtensionError)
    print(
        io,
        "MissingMetaExtensionError: `", err.func,
        "` requires the `", err.pkg,
        "` weak-dependency extension; run `using ", err.pkg, "` first."
    )
    return nothing
end
