# Live cross-language parity validation against CRAN R (metafor, meta, metadat,
# clubSandwich, weightr) and Python (statsmodels.stats.meta_analysis, scipy.stats).
#
# Run from an environment with EcologicalMetaAnalysis loaded, e.g.:
#   R_LIBS_USER=/path/to/rlib PARITY_PYTHON=/path/to/python \
#     julia +1.13 validation/parity_metafor_statsmodels.jl

using EcologicalMetaAnalysis
using Statistics
using Test

const R_LIBS_USER = get(ENV, "R_LIBS_USER", "")
const PYTHON_BIN = get(ENV, "PARITY_PYTHON", get(ENV, "PYTHON", "python3"))

function run_r(script::String)::String
    cmd = isempty(R_LIBS_USER) ? `Rscript -e $script` :
        addenv(`Rscript -e $script`, "R_LIBS_USER" => R_LIBS_USER)
    return read(cmd, String)
end

function run_py(script::String)::String
    return read(`$PYTHON_BIN -c $script`, String)
end

function parse_kv(output::String)::Dict{String, String}
    d = Dict{String, String}()
    for line in eachline(IOBuffer(output))
        startswith(line, "KV:") || continue
        parts = split(line[4:end], "="; limit = 2)
        length(parts) == 2 && (d[strip(parts[1])] = strip(parts[2]))
    end
    return d
end

parse_f(d, k) = parse(Float64, d[k])
parse_fvec(d, k) = Float64[parse(Float64, s) for s in split(d[k], ",") if !isempty(strip(s))]
parse_svec(d, k) = String[String(strip(s)) for s in split(d[k], ",") if !isempty(strip(s))]

max_errs = Pair{String, Float64}[]
record_err!(name::String, val::Float64) = push!(max_errs, name => val)

println("=== Running Live CRAN R & Python Parity Suite ===")

# ------------------------------------------------------------------------------
# 1. R: metafor, meta, metadat, clubSandwich, weightr
# ------------------------------------------------------------------------------
r_script = raw"""
suppressPackageStartupMessages({
  library(metafor)
  library(meta)
  library(metadat)
  library(clubSandwich)
  library(weightr)
})
kv <- function(k, v) {
  if (is.numeric(v)) {
    cat(sprintf("KV:%s=%s\n", k, paste(sprintf("%.16e", v), collapse=",")))
  } else {
    cat(sprintf("KV:%s=%s\n", k, paste(as.character(v), collapse=",")))
  }
}

# A. escalc checks
m1 <- c(12, 15, 9.5); sd1 <- c(2, 3, 1.8); n1 <- c(10, 12, 14)
m2 <- c(10, 11, 8.2); sd2 <- c(1.5, 2.5, 1.6); n2 <- c(10, 12, 14)
e_rom0 <- escalc(measure="ROM", m1i=m1, sd1i=sd1, n1i=n1, m2i=m2, sd2i=sd2, n2i=n2, correct=FALSE, vtype="LS")
e_rom1 <- escalc(measure="ROM", m1i=m1, sd1i=sd1, n1i=n1, m2i=m2, sd2i=sd2, n2i=n2, correct=TRUE, vtype="LS2")
e_smd_ub <- escalc(measure="SMD", m1i=m1, sd1i=sd1, n1i=n1, m2i=m2, sd2i=sd2, n2i=n2, vtype="UB")
e_smd_ls <- escalc(measure="SMD", m1i=m1, sd1i=sd1, n1i=n1, m2i=m2, sd2i=sd2, n2i=n2, vtype="LS")
e_zcor <- escalc(measure="ZCOR", ri=c(0.3, -0.5, 0.72), ni=c(25, 40, 18))
e_or <- escalc(measure="OR", ai=c(10, 5, 0), bi=c(20, 15, 12), ci=c(5, 8, 4), di=c(25, 12, 16))
e_rr <- escalc(measure="RR", ai=c(10, 5, 0), bi=c(20, 15, 12), ci=c(5, 8, 4), di=c(25, 12, 16))
e_mn <- escalc(measure="MN", mi=c(5.0, 6.2, 4.1), sdi=c(1.1, 1.4, 0.9), ni=c(15, 20, 12))
e_md <- escalc(measure="MD", m1i=m1, sd1i=sd1, n1i=n1, m2i=m2, sd2i=sd2, n2i=n2)
e_plo <- escalc(measure="PLO", xi=c(8, 3, 0), ni=c(20, 15, 10))
kv("es_rom0_y", e_rom0$yi); kv("es_rom0_v", e_rom0$vi)
kv("es_rom1_y", e_rom1$yi); kv("es_rom1_v", e_rom1$vi)
kv("es_smd_ub_y", e_smd_ub$yi); kv("es_smd_ub_v", e_smd_ub$vi)
kv("es_smd_ls_v", e_smd_ls$vi)
kv("es_zcor_y", e_zcor$yi); kv("es_zcor_v", e_zcor$vi)
kv("es_or_y", e_or$yi); kv("es_or_v", e_or$vi)
kv("es_rr_y", e_rr$yi); kv("es_rr_v", e_rr$vi)
kv("es_mn_y", e_mn$yi); kv("es_mn_v", e_mn$vi)
kv("es_md_y", e_md$yi); kv("es_md_v", e_md$vi)
kv("es_plo_y", e_plo$yi); kv("es_plo_v", e_plo$vi)

# B. dat.curtis1998 (k=102 ecological CO2 biomass lnRR dataset)
dat <- escalc(measure="ROM", m1i=m1i, sd1i=sd1i, n1i=n1i, m2i=m2i, sd2i=sd2i, n2i=n2i,
              correct=FALSE, vtype="LS", data=dat.curtis1998)
kv("curtis_y", dat$yi)
kv("curtis_v", dat$vi)
kv("curtis_co2", dat$co2.ambi)
kv("curtis_time", dat$time)

for (m in c("FE", "DL", "REML", "ML", "PM", "SJ", "HE")) {
  f <- rma(yi, vi, data=dat, method=m, control=list(threshold=1e-12, tol=1e-13, maxiter=1000))
  kv(paste0("c_", m, "_mu"), f$b[1])
  kv(paste0("c_", m, "_se"), f$se)
  kv(paste0("c_", m, "_tau2"), f$tau2)
  kv(paste0("c_", m, "_Q"), f$QE)
  kv(paste0("c_", m, "_I2"), f$I2 / 100)
  kv(paste0("c_", m, "_H2"), f$H2)
  kv(paste0("c_", m, "_cil"), f$ci.lb)
  kv(paste0("c_", m, "_ciu"), f$ci.ub)
  kv(paste0("c_", m, "_p"), f$pval)
}

f_reml <- rma(yi, vi, data=dat, method="REML", control=list(threshold=1e-12, maxiter=1000))
f_knha <- rma(yi, vi, data=dat, method="REML", test="knha", control=list(threshold=1e-12, maxiter=1000))
ci_t2 <- confint(f_reml, control=list(tol=1e-12))$random[1, ]
p_reml <- predict(f_reml)
p_knha <- predict(f_knha)
mg_reml <- metagen(dat$yi, sqrt(dat$vi), method.tau="REML", prediction=TRUE, control=list(threshold=1e-12, maxiter=1000))

kv("c_knha_se", f_knha$se)
kv("c_knha_cil", f_knha$ci.lb)
kv("c_knha_ciu", f_knha$ci.ub)
kv("c_knha_p", f_knha$pval)
kv("c_tau2_cil", ci_t2[2])
kv("c_tau2_ciu", ci_t2[3])
kv("c_pi_reml", c(p_reml$pi.lb, p_reml$pi.ub))
kv("c_pi_knha", c(p_knha$pi.lb, p_knha$pi.ub))
kv("c_meta_mu", mg_reml$TE.random)
kv("c_meta_se", mg_reml$seTE.random)
kv("c_meta_tau2", mg_reml$tau2)

# Leave-one-out & influence on first 12 studies
sub <- dat[1:12, ]
fsub <- rma(yi, vi, data=sub, method="REML", control=list(threshold=1e-12, maxiter=1000))
l1o <- leave1out(fsub)
inf <- influence(fsub)$inf
bj <- suppressWarnings(baujat(fsub, plot=FALSE))
kv("l1o_mu", l1o$estimate)
kv("l1o_se", l1o$se)
kv("l1o_tau2", l1o$tau2)
kv("inf_rstudent", inf$rstudent)
kv("inf_dffits", inf$dffits)
kv("inf_cookd", inf$cook.d)
kv("inf_hat", inf$hat)
kv("inf_baujat_x", bj$x)
kv("inf_baujat_y", bj$y)

# C. Meta-regression on first 30 rows of dat.curtis1998
f_mr <- rma(yi, vi, mods = ~ co2.ambi + time, data=dat[1:30, ], method="REML", control=list(threshold=1e-12, maxiter=1000))
f_mr_hk <- rma(yi, vi, mods = ~ co2.ambi + time, data=dat[1:30, ], method="REML", test="knha", control=list(threshold=1e-12, maxiter=1000))
kv("mr_beta", as.vector(f_mr$b))
kv("mr_se", f_mr$se)
kv("mr_tau2", f_mr$tau2)
kv("mr_QE", f_mr$QE)
kv("mr_QM", f_mr$QM)
kv("mr_QMp", f_mr$QMp)
kv("mr_R2", f_mr$R2 / 100)
kv("mr_hk_se", f_mr_hk$se)
kv("mr_hk_QM", f_mr_hk$QM)
kv("mr_hk_QMp", f_mr_hk$QMp)

# D. Multilevel rma.mv + clubSandwich CR2 on dat.konstantopoulos2011
kdat <- dat.konstantopoulos2011
kv("konst_y", kdat$yi)
kv("konst_v", kdat$vi)
kv("konst_dist", kdat$district)
kv("konst_sch", kdat$school)
kv("konst_year", kdat$year)
f_mv <- rma.mv(yi, vi, random = ~ 1 | district/school, data=kdat, method="REML")
vc_mv <- vcovCR(f_mv, cluster=kdat$district, type="CR2")
ct_mv <- coef_test(f_mv, vcov=vc_mv, test="Satterthwaite")
kv("mv_mu", f_mv$b[1])
kv("mv_se", f_mv$se)
kv("mv_sigma2", f_mv$sigma2)
kv("mv_ll", as.numeric(logLik(f_mv)))
kv("cr2_se", ct_mv$SE)
kv("cr2_df", ct_mv$df_Satt)
kv("cr2_p", ct_mv$p_Satt)

# Multilevel meta-regression with CR2 (centered year for well-conditioned intercept)
kdat$year_c <- kdat$year - mean(kdat$year)
kv("konst_year_c", kdat$year_c)
f_mv_mr <- rma.mv(yi, vi, mods = ~ year_c, random = ~ 1 | district/school, data=kdat, method="REML")
vc_mv_mr <- vcovCR(f_mv_mr, cluster=kdat$district, type="CR2")
ct_mv_mr <- coef_test(f_mv_mr, vcov=vc_mv_mr, test="Satterthwaite")
kv("mvmr_beta", as.vector(f_mv_mr$b))
kv("mvmr_sigma2", f_mv_mr$sigma2)
kv("mvmr_cr2_se", ct_mv_mr$SE)
kv("mvmr_cr2_df", ct_mv_mr$df_Satt)
kv("mvmr_cr2_p", ct_mv_mr$p_Satt)

# E. Publication bias on dat.curtis1998
rt <- regtest(f_reml, model="lm")
rkt <- ranktest(f_reml)
tf_l0 <- trimfill(f_reml, estimator="L0")
tf_r0 <- trimfill(f_reml, estimator="R0")
f_fe <- rma(yi, vi, data=dat, method="FE")
tf_fe_l0 <- trimfill(f_fe, estimator="L0")
kv("tf_fe_k0", tf_fe_l0$k0); kv("tf_fe_mu", tf_fe_l0$b[1]); kv("tf_fe_se", tf_fe_l0$se)
fs_ros <- fsn(yi, vi, data=dat, type="Rosenthal")
fs_orw <- fsn(yi, vi, data=dat, type="Orwin", target=0.1)
sm <- selmodel(f_reml, type="stepfun", steps=0.025)
wf <- suppressMessages(weightfunct(dat$yi, dat$vi, steps=c(0.025, 1)))
kv("eg_t", rt$zval); kv("eg_p", rt$pval); kv("eg_est", rt$est); kv("eg_df", rt$dfs)
kv("bg_tau", rkt$tau); kv("bg_p", rkt$pval)
kv("tf_l0_k0", tf_l0$k0); kv("tf_l0_side", tf_l0$side); kv("tf_l0_mu", tf_l0$b[1]); kv("tf_l0_se", tf_l0$se)
kv("tf_r0_k0", tf_r0$k0); kv("tf_r0_side", tf_r0$side); kv("tf_r0_mu", tf_r0$b[1]); kv("tf_r0_se", tf_r0$se)
kv("fs_ros", fs_ros$fsnum)
kv("fs_orw", fs_orw$fsnum)
kv("sm_mu", sm$b[1]); kv("sm_tau2", sm$tau2); kv("sm_w2", sm$delta[2]); kv("sm_ll", as.numeric(logLik(sm)))
kv("wf_mu", wf[[2]]$par[2]); kv("wf_tau2", wf[[2]]$par[1]); kv("wf_w2", wf[[2]]$par[3])
"""

r_out = parse_kv(run_r(r_script))

# A. escalc parity (< 1e-12)
m1 = [12.0, 15.0, 9.5]; sd1 = [2.0, 3.0, 1.8]; n1 = [10, 12, 14]
m2 = [10.0, 11.0, 8.2]; sd2 = [1.5, 2.5, 1.6]; n2 = [10, 12, 14]
let es_err = 0.0
    for (tbl, ky, kv_k) in (
            (escalc(:lnRR; m1, sd1, n1, m2, sd2, n2), "es_rom0_y", "es_rom0_v"),
            (escalc(:lnRR_lajeunesse; m1, sd1, n1, m2, sd2, n2), "es_rom1_y", "es_rom1_v"),
            (escalc(:hedges_g; m1, sd1, n1, m2, sd2, n2, vtype = :UB), "es_smd_ub_y", "es_smd_ub_v"),
            (escalc(:hedges_g; m1, sd1, n1, m2, sd2, n2, vtype = :LS), "es_smd_ub_y", "es_smd_ls_v"),
            (escalc(:fishers_z; r = [0.3, -0.5, 0.72], n = [25, 40, 18]), "es_zcor_y", "es_zcor_v"),
            (escalc(:log_or; a = [10, 5, 0], b = [20, 15, 12], c = [5, 8, 4], d = [25, 12, 16]), "es_or_y", "es_or_v"),
            (escalc(:log_rr; a = [10, 5, 0], b = [20, 15, 12], c = [5, 8, 4], d = [25, 12, 16]), "es_rr_y", "es_rr_v"),
            (escalc(:raw_mean; m = [5.0, 6.2, 4.1], sd = [1.1, 1.4, 0.9], n = [15, 20, 12]), "es_mn_y", "es_mn_v"),
            (escalc(:raw_diff; m1, sd1, n1, m2, sd2, n2), "es_md_y", "es_md_v"),
            (escalc(:logit_prop; x = [8, 3, 0], n = [20, 15, 10]), "es_plo_y", "es_plo_v"),
        )
        es_err = max(es_err, maximum(abs.(tbl.yi .- parse_fvec(r_out, ky))))
        es_err = max(es_err, maximum(abs.(tbl.vi .- parse_fvec(r_out, kv_k))))
    end
    record_err!("escalc (all 10 measures vs metafor)", es_err)
    @assert es_err < 1.0e-12 "escalc error too large: $es_err"
end

# B. Univariate meta-analysis parity on dat.curtis1998 (k=102)
cy = parse_fvec(r_out, "curtis_y")
cv = parse_fvec(r_out, "curtis_v")
for m in (:FE, :DL, :PM, :SJ, :HE, :REML, :ML)
    ms = String(m)
    fit = fit_meta_analysis(cy, cv; method = m)
    e = max(
        abs(fit.mu - parse_f(r_out, "c_$(ms)_mu")),
        abs(fit.se - parse_f(r_out, "c_$(ms)_se")),
        abs(fit.tau2 - parse_f(r_out, "c_$(ms)_tau2")),
        abs(fit.Q - parse_f(r_out, "c_$(ms)_Q")),
        abs(fit.I2 - parse_f(r_out, "c_$(ms)_I2")),
        abs(fit.H2 - parse_f(r_out, "c_$(ms)_H2")),
        abs(fit.ci_lower - parse_f(r_out, "c_$(ms)_cil")),
        abs(fit.ci_upper - parse_f(r_out, "c_$(ms)_ciu")),
        abs(fit.pval - parse_f(r_out, "c_$(ms)_p")),
    )
    record_err!("rma.uni :$ms (dat.curtis1998 vs metafor)", e)
    tol = m in (:REML, :ML) ? 1.0e-6 : 1.0e-8
    @assert e < tol "rma.uni :$ms error $e >= $tol"
end

# HKSJ, Q-profile tau2 CI, prediction intervals, meta::metagen
fit_reml = fit_meta_analysis(cy, cv; method = :REML)
fit_knha = fit_meta_analysis(cy, cv; method = :REML, hksj = true)
e_hksj = max(
    abs(fit_knha.se - parse_f(r_out, "c_knha_se")),
    abs(fit_knha.ci_lower - parse_f(r_out, "c_knha_cil")),
    abs(fit_knha.ci_upper - parse_f(r_out, "c_knha_ciu")),
    abs(fit_knha.pval - parse_f(r_out, "c_knha_p")),
)
record_err!("HKSJ / knha (vs metafor)", e_hksj)
@assert e_hksj < 1.0e-8

e_t2ci = max(
    abs(fit_reml.tau2_ci[1] - parse_f(r_out, "c_tau2_cil")),
    abs(fit_reml.tau2_ci[2] - parse_f(r_out, "c_tau2_ciu")),
)
record_err!("Q-profile tau2 CI (vs metafor::confint)", e_t2ci)
@assert e_t2ci < 1.0e-7

pi_reml = prediction_interval(fit_reml; method = :metafor)
pi_knha = prediction_interval(fit_knha; method = :metafor)
e_pi = max(
    maximum(abs.([pi_reml.lower, pi_reml.upper] .- parse_fvec(r_out, "c_pi_reml"))),
    maximum(abs.([pi_knha.lower, pi_knha.upper] .- parse_fvec(r_out, "c_pi_knha"))),
)
record_err!("prediction_interval (vs metafor::predict)", e_pi)
@assert e_pi < 1.0e-7

e_meta = max(
    abs(fit_reml.mu - parse_f(r_out, "c_meta_mu")),
    abs(fit_reml.se - parse_f(r_out, "c_meta_se")),
    abs(fit_reml.tau2 - parse_f(r_out, "c_meta_tau2")),
)
record_err!("REML (vs CRAN meta::metagen)", e_meta)
@assert e_meta < 1.0e-7

# Leave-one-out & influence diagnostics on subset
fit_sub = fit_meta_analysis(cy[1:12], cv[1:12]; method = :REML)
l1o = leave_one_out(fit_sub)
inf = influence_diagnostics(fit_sub)
e_diag = max(
    maximum(abs.(l1o.mu .- parse_fvec(r_out, "l1o_mu"))),
    maximum(abs.(l1o.se .- parse_fvec(r_out, "l1o_se"))),
    maximum(abs.(l1o.tau2 .- parse_fvec(r_out, "l1o_tau2"))),
    maximum(abs.(inf.rstudent .- parse_fvec(r_out, "inf_rstudent"))),
    maximum(abs.(inf.dffits .- parse_fvec(r_out, "inf_dffits"))),
    maximum(abs.(inf.cook_d .- parse_fvec(r_out, "inf_cookd"))),
    maximum(abs.(inf.hat .- parse_fvec(r_out, "inf_hat"))),
    maximum(abs.(inf.baujat_x .- parse_fvec(r_out, "inf_baujat_x"))),
    maximum(abs.(inf.baujat_y .- parse_fvec(r_out, "inf_baujat_y"))),
)
record_err!("leave1out + influence + baujat (vs metafor)", e_diag)
@assert e_diag < 1.0e-6

# C. Meta-regression parity
co2 = parse_fvec(r_out, "curtis_co2")[1:30]
tm = parse_fvec(r_out, "curtis_time")[1:30]
X_mr = hcat(co2, tm)
mr = fit_meta_regression(cy[1:30], cv[1:30], X_mr; method = :REML)
mr_hk = fit_meta_regression(cy[1:30], cv[1:30], X_mr; method = :REML, hksj = true)
e_mr = max(
    maximum(abs.(mr.beta .- parse_fvec(r_out, "mr_beta"))),
    maximum(abs.(mr.se .- parse_fvec(r_out, "mr_se"))),
    abs(mr.tau2 - parse_f(r_out, "mr_tau2")),
    abs(mr.QE - parse_f(r_out, "mr_QE")),
    abs(mr.QM - parse_f(r_out, "mr_QM")),
    abs(mr.QM_pval - parse_f(r_out, "mr_QMp")),
    abs(mr.R2 - parse_f(r_out, "mr_R2")),
    maximum(abs.(mr_hk.se .- parse_fvec(r_out, "mr_hk_se"))),
    abs(mr_hk.QM - parse_f(r_out, "mr_hk_QM")),
    abs(mr_hk.QM_pval - parse_f(r_out, "mr_hk_QMp")),
)
record_err!("meta-regression + HKSJ (vs metafor::rma)", e_mr)
@assert e_mr < 1.0e-6

# D. Multilevel rma.mv + clubSandwich CR2 parity on dat.konstantopoulos2011
ky = parse_fvec(r_out, "konst_y")
kv_d = parse_fvec(r_out, "konst_v")
kdist = parse_svec(r_out, "konst_dist")
kyear = parse_fvec(r_out, "konst_year_c")

mv = fit_multilevel_meta(ky, kv_d, kdist; method = :REML)
ref_s2 = parse_fvec(r_out, "mv_sigma2")
e_mv = max(
    abs(mv.mu - parse_f(r_out, "mv_mu")),
    abs(mv.se - parse_f(r_out, "mv_se")),
    abs(mv.sigma2_between - ref_s2[1]),
    abs(mv.sigma2_within - ref_s2[2]),
    abs(mv.loglik - parse_f(r_out, "mv_ll")),
)
record_err!("rma.mv multilevel (konstantopoulos2011 vs metafor)", e_mv)
@assert e_mv < 1.0e-6

cr = robust_variance_cr2(mv)
e_cr2 = max(
    abs(cr.se[1] - parse_f(r_out, "cr2_se")),
    abs(cr.df[1] - parse_f(r_out, "cr2_df")),
    abs(cr.pval[1] - parse_f(r_out, "cr2_p")),
)
record_err!("CR2 + Satterthwaite (vs clubSandwich)", e_cr2)
@assert e_cr2 < 1.0e-6

mvmr = fit_multilevel_meta(ky, kv_d, kdist; X = kyear, method = :REML)
cr_mvmr = robust_variance_cr2(mvmr)
e_mvmr = max(
    maximum(abs.(mvmr.beta .- parse_fvec(r_out, "mvmr_beta"))),
    maximum(abs.([mvmr.sigma2_between, mvmr.sigma2_within] .- parse_fvec(r_out, "mvmr_sigma2"))),
    maximum(abs.(cr_mvmr.se .- parse_fvec(r_out, "mvmr_cr2_se"))),
    maximum(abs.(cr_mvmr.df .- parse_fvec(r_out, "mvmr_cr2_df"))),
    maximum(abs.(cr_mvmr.pval .- parse_fvec(r_out, "mvmr_cr2_p"))),
)
record_err!("multilevel MR + CR2 (vs metafor + clubSandwich)", e_mvmr)
@assert e_mvmr < 1.0e-6

# E. Publication bias parity on dat.curtis1998
eg = egger_test(fit_reml)
e_eg = max(
    abs(eg.tval - parse_f(r_out, "eg_t")),
    abs(eg.pval - parse_f(r_out, "eg_p")),
    abs(eg.intercept - parse_f(r_out, "eg_est")),
    abs(eg.df - parse_f(r_out, "eg_df")),
)
record_err!("egger_test (vs metafor::regtest lm)", e_eg)
@assert e_eg < 1.0e-8

bg = begg_rank_test(fit_reml)
e_bg = max(
    abs(bg.tau - parse_f(r_out, "bg_tau")),
    abs(bg.pval - parse_f(r_out, "bg_p")),
)
record_err!("begg_rank_test (vs metafor::ranktest)", e_bg)
@assert e_bg < 1.0e-8

tf_l0 = trim_and_fill(fit_reml; estimator = :L0)
tf_r0 = trim_and_fill(fit_reml; estimator = :R0)
@assert tf_l0.k0 == round(Int, parse_f(r_out, "tf_l0_k0"))
@assert String(tf_l0.side) == r_out["tf_l0_side"]
@assert tf_r0.k0 == round(Int, parse_f(r_out, "tf_r0_k0"))
@assert String(tf_r0.side) == r_out["tf_r0_side"]
e_tf = max(
    abs(tf_l0.adjusted.mu - parse_f(r_out, "tf_l0_mu")),
    abs(tf_l0.adjusted.se - parse_f(r_out, "tf_l0_se")),
    abs(tf_r0.adjusted.mu - parse_f(r_out, "tf_r0_mu")),
    abs(tf_r0.adjusted.se - parse_f(r_out, "tf_r0_se")),
)
record_err!("trim_and_fill L0/R0 REML (vs metafor::trimfill)", e_tf)
@assert e_tf < 1.0e-6 "trimfill REML err $e_tf"

tf_fe = trim_and_fill(fit_meta_analysis(cy, cv; method = :FE); estimator = :L0)
@assert tf_fe.k0 == round(Int, parse_f(r_out, "tf_fe_k0"))
e_tf_fe = max(
    abs(tf_fe.adjusted.mu - parse_f(r_out, "tf_fe_mu")),
    abs(tf_fe.adjusted.se - parse_f(r_out, "tf_fe_se")),
)
record_err!("trim_and_fill L0 FE (vs metafor::trimfill)", e_tf_fe)
@assert e_tf_fe < 1.0e-10 "trimfill FE err $e_tf_fe"

fs_ros = failsafe_n(fit_reml; method = :rosenthal)
fs_orw = failsafe_n(fit_reml; method = :orwin, target = 0.1)
@assert fs_ros.failsafe_n == round(Int, parse_f(r_out, "fs_ros"))
@assert fs_orw.failsafe_n == round(Int, parse_f(r_out, "fs_orw"))
record_err!("failsafe_n Rosenthal/Orwin (vs metafor::fsn)", 0.0)

sm = selection_model(fit_reml; steps = [0.025])
e_sm_mf = max(
    abs(sm.mu - parse_f(r_out, "sm_mu")),
    abs(sm.tau2 - parse_f(r_out, "sm_tau2")),
    abs(sm.weights[2] - parse_f(r_out, "sm_w2")),
    abs(sm.loglik_adjusted - parse_f(r_out, "sm_ll")),
)
record_err!("selection_model (vs metafor::selmodel)", e_sm_mf)
@assert e_sm_mf < 1.0e-5 "selmodel err $e_sm_mf"

e_sm_wf = max(
    abs(sm.mu - parse_f(r_out, "wf_mu")),
    abs(sm.tau2 - parse_f(r_out, "wf_tau2")),
    abs(sm.weights[2] - parse_f(r_out, "wf_w2")),
)
record_err!("selection_model (vs weightr::weightfunct)", e_sm_wf)
@assert e_sm_wf < 5.0e-4 "weightr err $e_sm_wf"

# ------------------------------------------------------------------------------
# 2. Python: statsmodels.stats.meta_analysis.combine_effects & scipy.stats
# ------------------------------------------------------------------------------
py_y_str = join([string(x) for x in cy], ",")
py_v_str = join([string(x) for x in cv], ",")
py_script = """
import numpy as np
from statsmodels.stats.meta_analysis import combine_effects
y = np.array([$py_y_str], dtype=float)
v = np.array([$py_v_str], dtype=float)
r_dl = combine_effects(y, v, method_re="dl")
r_pm = combine_effects(y, v, method_re="iterated")
print(f"KV:py_fe_mu={r_dl.mean_effect_fe:.16e}")
print(f"KV:py_fe_se={r_dl.sd_eff_w_fe:.16e}")
print(f"KV:py_dl_mu={r_dl.mean_effect_re:.16e}")
print(f"KV:py_dl_se={r_dl.sd_eff_w_re:.16e}")
print(f"KV:py_dl_hksj={r_dl.sd_eff_w_re_hksj:.16e}")
print(f"KV:py_dl_tau2={r_dl.tau2:.16e}")
print(f"KV:py_q={r_dl.q:.16e}")
print(f"KV:py_i2={r_dl.i2:.16e}")
print(f"KV:py_h2={r_dl.h2:.16e}")
print(f"KV:py_pm_mu={r_pm.mean_effect_re:.16e}")
print(f"KV:py_pm_se={r_pm.sd_eff_w_re:.16e}")
print(f"KV:py_pm_tau2={r_pm.tau2:.16e}")
"""
py_out = parse_kv(run_py(py_script))

fit_fe = fit_meta_analysis(cy, cv; method = :FE)
fit_dl = fit_meta_analysis(cy, cv; method = :DL)
fit_dl_hk = fit_meta_analysis(cy, cv; method = :DL, hksj = true)
fit_pm = fit_meta_analysis(cy, cv; method = :PM)

e_py = max(
    abs(fit_fe.mu - parse_f(py_out, "py_fe_mu")),
    abs(fit_fe.se - parse_f(py_out, "py_fe_se")),
    abs(fit_dl.mu - parse_f(py_out, "py_dl_mu")),
    abs(fit_dl.se - parse_f(py_out, "py_dl_se")),
    abs(fit_dl_hk.se - parse_f(py_out, "py_dl_hksj")),
    abs(fit_dl.tau2 - parse_f(py_out, "py_dl_tau2")),
    abs(fit_dl.Q - parse_f(py_out, "py_q")),
    abs(fit_dl.I2 - parse_f(py_out, "py_i2")),
    abs(fit_dl.H2 - parse_f(py_out, "py_h2")),
    abs(fit_pm.mu - parse_f(py_out, "py_pm_mu")),
    abs(fit_pm.se - parse_f(py_out, "py_pm_se")),
    abs(fit_pm.tau2 - parse_f(py_out, "py_pm_tau2")),
)
record_err!("FE/DL/PM/HKSJ (dat.curtis1998 vs Python statsmodels)", e_py)
@assert e_py < 1.0e-8 "statsmodels parity error too large: $e_py"

println("\n=== Parity Summary (All Checks Passed!) ===")
for (label, err) in max_errs
    println("  ", rpad(label, 52), " max |diff| = ", err)
end
