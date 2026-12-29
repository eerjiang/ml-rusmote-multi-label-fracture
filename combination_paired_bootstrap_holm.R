###############################################################################
# Combination-level paired bootstrap test + Holm-Bonferroni adjustment
#
# GOAL
#   Test the pre-specified hypothesis that the COMBINATION
#       "ML-RUSMOTE (preprocessing) + DNN (classifier)"
#   attains the highest score among all 21 preprocessing x classifier
#   combinations.  The comparison unit is the COMBINATION, not the algorithm.
#
# DATA
#   Pre-computed bootstrap replicate values, one row per
#   (algorithm x classifier x bootstrap_rep).  NO re-training / re-prediction
#   is done here; we only pair by bootstrap_rep, form the paired-difference
#   distribution, read percentile CIs, compute two-sided p values and apply
#   Holm-Bonferroni WITHIN EACH METRIC.
#
#   PAIRING assumption: at every replicate b (seed = 123 + b), ALL 21
#   combinations are scored on the SAME resampled instance set, so the
#   difference between two combinations at the same bootstrap_rep is a
#   properly paired quantity.  This is the same bootstrap run used for
#   Tables 1 / 2 and S1; it does NOT constitute external validation.
#
#   Input columns expected in the CSV:
#       algorithm, classifier, bootstrap_rep,
#       macro_f1_bts, mcc_bts, prauc_bts, macro_auc_bts
#
# REFERENCE (pre-specified, fixed a priori -- NOT chosen after seeing results)
#       algorithm = "ML-RUSMOTE", classifier = "dnn"
# COMPARATORS
#       the other 20 combinations.
# HOLM FAMILIES
#       one family PER METRIC, 20 comparisons per family (controls the
#       family-wise error rate at 5% within each metric).  Macro-F1 and MCC
#   are reported as exploratory; the confirmatory claim rests on Macro-AUC.
#
# All comments and console output are in English.
# Run with:   Rscript combination_paired_bootstrap_holm.R
# Dependencies: base R only (no extra packages required).
###############################################################################

## ---- 0. Configuration -----------------------------------------------------
IN_FILE <- "output/holdout/20261211/tbl_bootstrap1000_7algo_3clf_ireland.csv"   # <-- change to your path
OUT_DIR <- "output/holdout/20261211/combination/"                 # <-- change to your output folder

REF_ALGO <- "ml-rusmote"   # pre-specified reference preprocessing method
REF_CLF  <- "dnn"          # pre-specified reference classifier
ALPHA    <- 0.05           # family-wise error rate for Holm adjustment

# metric display name -> column name in the CSV
METRICS <- c(macro_f1 = "macro_f1_bts",
             mcc       = "mcc_bts",
             prauc     = "prauc_bts",
             macro_auc = "macro_auc_bts")

# feasible range per metric, used to truncate percentile CIs.
# NOTE: Macro-F1 / PRAUC / AUC live in [0,1]; MCC lives in [-1,1].
FEASIBLE <- list(macro_f1 = c(0, 1),
                 mcc       = c(-1, 1),
                 prauc     = c(0, 1),
                 macro_auc = c(0, 1))

## ---- 1. Load data ---------------------------------------------------------
df <- read.csv(IN_FILE, stringsAsFactors = FALSE)
stopifnot(all(c("algorithm", "classifier", "bootstrap_rep") %in% names(df)),
          all(METRICS %in% names(df)))

# build a single combination key: "<algorithm> + <classifier>"
df$combo <- paste(df$algorithm, df$classifier, sep = " + ")
REF_COMBO <- paste(REF_ALGO, REF_CLF, sep = " + ")

if (!REF_COMBO %in% unique(df$combo))
  stop(sprintf("Reference combination '%s' not found.", REF_COMBO))

combos      <- sort(unique(df$combo))
comparators <- setdiff(combos, REF_COMBO)        # the other 20 combinations

dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

## ---- 2. Helper functions --------------------------------------------------
# Metric series for one COMBINATION, indexed by bootstrap_rep and ordered by
# rep, so that pairing across combinations is by bootstrap_rep.
get_series <- function(combo, col) {
  d <- df[df$combo == combo, c("bootstrap_rep", col)]
  d <- d[order(d$bootstrap_rep), , drop = FALSE]
  stats::setNames(d[[col]], d$bootstrap_rep)
}

# Two-sided bootstrap p from the paired-difference distribution.
# +1 correction avoids p = 0 when one tail has zero mass; clipped to <= 1.
# delta here = reference combination - comparator combination.
two_sided_p <- function(delta) {
  B  <- length(delta)
  le <- sum(delta <= 0)          # replicates where comparator >= reference
  ge <- sum(delta >= 0)          # replicates where comparator <= reference
  p  <- (1 + 2 * min(le, ge)) / (B + 1)
  min(p, 1)
}

# Percentile 95% CI, truncated to the metric's feasible range.
pct_ci <- function(x, bounds) {
  lo <- max(stats::quantile(x, 0.025, na.rm = TRUE), bounds[1])
  hi <- min(stats::quantile(x, 0.975, na.rm = TRUE), bounds[2])
  c(lo = lo, hi = hi)
}

sig_star <- function(p)
  ifelse(p < 0.001, "***", ifelse(p < 0.01, "**", ifelse(p < 0.05, "*", "ns")))

## ---- 3. Reference point estimate + CI (for the combination table) ---------
ci_rows <- list()
for (combo in combos) {
  for (mname in names(METRICS)) {
    col    <- METRICS[[mname]]
    bounds <- FEASIBLE[[mname]]
    vec    <- get_series(combo, col)
    ci     <- pct_ci(vec, bounds)
    ci_rows[[length(ci_rows) + 1]] <- data.frame(
      combo  = combo,
      metric = mname,
      point  = round(mean(vec, na.rm = TRUE), 4),
      ci_lo  = round(unname(ci["lo"]), 4),
      ci_hi  = round(unname(ci["hi"]), 4),
      reference = (combo == REF_COMBO),
      stringsAsFactors = FALSE)
  }
}

## ---- 4. Main loop: one Holm family per metric (20 comparisons) ------------
test_rows <- list()
for (mname in names(METRICS)) {
  col     <- METRICS[[mname]]
  ref_vec <- get_series(REF_COMBO, col)
  
  fam <- data.frame(comparator = character(0), delta = numeric(0),
                    d_lo = numeric(0), d_hi = numeric(0),
                    p_raw = numeric(0), stringsAsFactors = FALSE)
  
  for (cmp in comparators) {
    cmp_vec <- get_series(cmp, col)
    
    # align by bootstrap_rep (the pairing key)
    common <- intersect(names(ref_vec), names(cmp_vec))
    delta  <- ref_vec[common] - cmp_vec[common]   # positive => REF is higher
    
    ci_d <- pct_ci(delta, c(-1, 1))
    fam <- rbind(fam, data.frame(
      comparator = cmp,
      delta = round(mean(delta, na.rm = TRUE), 4),
      d_lo  = round(unname(ci_d["lo"]), 4),
      d_hi  = round(unname(ci_d["hi"]), 4),
      p_raw = two_sided_p(delta),
      stringsAsFactors = FALSE))
  }
  
  # Holm-Bonferroni WITHIN this metric family (20 comparisons)
  fam$p_holm     <- stats::p.adjust(fam$p_raw, method = "holm")
  fam$significance <- sig_star(fam$p_holm)
  fam$metric     <- mname
  test_rows[[length(test_rows) + 1]] <- fam
}

test_tab <- do.call(rbind, test_rows)
ci_tab   <- do.call(rbind, ci_rows)

## ---- 5. Order columns & write outputs -------------------------------------
test_tab <- test_tab[, c("metric", "comparator", "delta", "d_lo", "d_hi",
                         "p_raw", "p_holm", "significance")]
test_tab$p_raw  <- round(test_tab$p_raw, 4)
test_tab$p_holm <- round(test_tab$p_holm, 4)

out_test <- file.path(OUT_DIR, "combination_bootstrap_p.csv")
out_ci   <- file.path(OUT_DIR, "combination_bootstrap_ci.csv")
write.csv(test_tab, out_test, row.names = FALSE)
write.csv(ci_tab,   out_ci,   row.names = FALSE)

## ---- 6. Console report ----------------------------------------------------
cat("\n===== Combination-level paired bootstrap + Holm-Bonferroni =====\n")
cat(sprintf("Reference combination : %s\n", REF_COMBO))
cat(sprintf("Comparators           : %d combinations\n", length(comparators)))
cat(sprintf("Metrics               : %s\n", paste(names(METRICS), collapse = ", ")))
cat("Method                : paired bootstrap (percentile, +1-corrected two-sided p)\n")
cat("CI                    : percentile 95% (2.5/97.5), truncated to feasible range\n")
cat("p definition          : delta = ML-RUSMOTE+DNN - comparator; p = min((1+2*min(#{d<=0},#{d>=0}))/(B+1), 1)\n")
cat("Holm family           : one per metric; 20 comparisons per family\n")
cat("Interpretation note   : a significant result marks a paired DIFFERENCE; the\n")
cat("                        sign of delta gives direction (positive favours the\n")
cat("                        reference).  This is a COMBINATION-level comparison,\n")
cat("                        NOT a statistical interaction between preprocessing\n")
cat("                        and classifier, and NOT external validation.\n\n")

cat("----- Significance summary by metric (Holm-adjusted) -----\n")
print(table(test_tab$metric, test_tab$significance))

cat("\n----- Significant comparisons (Holm p < 0.05) -----\n")
sig <- test_tab[test_tab$p_holm < ALPHA, ]
if (nrow(sig) == 0) {
  cat("None.\n")
} else {
  sig <- sig[order(sig$metric, sig$p_holm), ]
  print(sig, row.names = FALSE)
}

cat("\n----- Direction of significant differences -----\n")
if (nrow(sig) > 0) {
  cat(sprintf("Higher than reference : %d\n", sum(sig$delta > 0)))
  cat(sprintf("Lower  than reference : %d\n", sum(sig$delta < 0)))
}

cat("\nAll results written to:\n  ",
    normalizePath(out_test), "\n  ", normalizePath(out_ci), "\n", sep = "")
