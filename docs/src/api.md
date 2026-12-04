# API Reference

```@meta
CurrentModule = EcologicalMetaAnalysis
```

## Module Overview

```@docs
EcologicalMetaAnalysis
```

## Exceptions

```@docs
EcologicalMetaAnalysisError
MetaAnalysisValidationError
MissingMetaExtensionError
```

## Ecological Effect-Size Engine

```@docs
VALID_EFFECT_MEASURES
EffectSizeTable
escalc
z_to_r
GearyCheckResult
geary_check
```

## Univariate Fixed- & Random-Effects Meta-Analysis

```@docs
VALID_META_METHODS
MetaAnalysisResult
fit_meta_analysis
PredictionInterval
prediction_interval
LeaveOneOutResult
leave_one_out
InfluenceDiagnostics
influence_diagnostics
```

## Meta-Regression, Multilevel/Phylogenetic REML & CR2 Robust Variance

```@docs
MetaRegressionResult
fit_meta_regression
MultilevelMetaResult
fit_multilevel_meta
ClusterRobustResult
robust_variance_cr2
```

## Cross-Taxon Proxy Transfer, Publication Bias & Replication Triage

```@docs
ProxyTransferModel
apply_proxy_transfer
EggerTestResult
egger_test
BeggRankTestResult
begg_rank_test
TrimAndFillResult
trim_and_fill
PetPeeseResult
pet_peese
SelectionModelResult
selection_model
FailsafeNResult
failsafe_n
ioannidis_ppv
WinnersCurseResult
winners_curse_shrinkage
ReplicationPowerResult
replication_power
```

## Provenance Bridge & Weak-Dependency Extensions

```@docs
to_literature_parameter
predictive_sample_belief
transfer_credal_set
site_calibration_study
to_mc_node
meta_derivation_event
```
