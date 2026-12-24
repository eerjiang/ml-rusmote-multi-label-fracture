
###############################################################################
# Paired bootstrap test + Holm-Bonferroni adjustment
#
# Data: pre-computed bootstrap replicate values (one row per algorithm x
#       classifier x bootstrap_rep). NO model re-training / re-prediction is
#       performed here; we only pair by bootstrap_rep, form the difference
#       distribution, read off percentile CIs, compute two-sided p values and
#       apply Holm-Bonferroni within each (classifier x metric) family.
#
# Input columns expected:
#   algorithm, classifier, bootstrap_rep,
#   macro_f1_bts, mcc_bts, prauc_bts, macro_auc_bts
#
# All comments and console output are in English.
# Run with:  Rscript paired_bootstrap_holm.R
# Dependencies: base R only (no extra packages required).
###############################################################################

## ---- 0. Configuration -----------------------------------------------------
IN_FILE <- "output/holdout/20261211/tbl_bootstrap1000_7algo_3clf_ireland.csv"   # <-- change to your path
OUT_DIR <- "output/holdout/20261211/"                                   # <-- change to your output folder

REF       <- "ML-RUSMOTE"   # reference (proposed) method; always the baseline
ALPHA     <- 0.05           # family-wise error rate for Holm adjustment
BOOT_NAME <- "paired bootstrap (percentile, +1-corrected two-sided p)"

# metric display name -> column name in the CSV
METRICS <- c(macro_f1 = "macro_f1_bts",
             mcc       = "mcc_bts",
             prauc     = "prauc_bts",
             macro_auc = "macro_auc_bts")

# feasible range per metric, used to truncate percentile CIs
# NOTE: Macro-F1 / PRAUC / AUC live in [0,1]; MCC lives in [-1,1].
FEASIBLE <- list(macro_f1 = c(0, 1),
                 mcc       = c(-1, 1),
                 prauc     = c(0, 1),
                 macro_auc = c(0, 1))

## ---- 1. Load data ---------------------------------------------------------
df <- read.csv(IN_FILE, stringsAsFactors = FALSE)
stopifnot(all(c("algorithm", "classifier", "bootstrap_rep") %in% names(df)),
          all(METRICS %in% names(df)))

if (!REF %in% unique(df$algorithm))
  stop(sprintf("Reference algorithm '%s' not found in column 'algorithm'.", REF))

dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

## ---- 2. Helper functions --------------------------------------------------
# Metric series for one algorithm+classifier, indexed by rep and ordered by
# rep, so that pairing across algorithms is by bootstrap_rep.
get_series <- function(clf, algo, col) {
  d <- df[df$classifier == clf & df$algorithm == algo,
          c("bootstrap_rep", col)]
  d <- d[order(d$bootstrap_rep), , drop = FALSE]
  stats::setNames(d[[col]], d$bootstrap_rep)
}

# Two-sided bootstrap p from the paired difference distribution.
# +1 correction avoids p = 0 when one tail has zero mass; clipped to <= 1.
# delta here = reference - comparator.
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

## ---- 3. Main loop ---------------------------------------------------------
classifiers <- sort(unique(df$classifier))
comparators <- setdiff(sort(unique(df$algorithm)), REF)

test_rows <- list()   # paired-test results  (for Supplementary Table S1)
ci_rows   <- list()   # per-method CIs       (for Table 1)

for (clf in classifiers) {
  
  # ---- (a) percentile CI for the reference method --------------------------
  for (mname in names(METRICS)) {
    col    <- METRICS[[mname]]
    bounds <- FEASIBLE[[mname]]
    ref_vec <- get_series(clf, REF, col)
    ci_ref  <- pct_ci(ref_vec, bounds)
    ci_rows[[length(ci_rows) + 1]] <- data.frame(
      classifier = clf, algorithm = REF, metric = mname,
      point = round(mean(ref_vec, na.rm = TRUE), 4),
      ci_lo = round(unname(ci_ref["lo"]), 4),
      ci_hi = round(unname(ci_ref["hi"]), 4),
      stringsAsFactors = FALSE)
  }
  
  # ---- (b) paired test; one family = (classifier x metric) -----------------
  for (mname in names(METRICS)) {
    col     <- METRICS[[mname]]
    bounds  <- FEASIBLE[[mname]]
    ref_vec <- get_series(clf, REF, col)
    
    fam <- data.frame(comparator = character(0), delta = numeric(0),
                      p_raw = numeric(0), stringsAsFactors = FALSE)
    
    for (cmp in comparators) {
      cmp_vec <- get_series(clf, cmp, col)
      
      # align by bootstrap_rep (the pairing key)
      common <- intersect(names(ref_vec), names(cmp_vec))
      r  <- ref_vec[common]; cc <- cmp_vec[common]
      delta <- r - cc                       # positive => ML-RUSMOTE is higher
      
      # per-comparator CI as well (handy for the paper table)
      ci_cmp <- pct_ci(cmp_vec, bounds)
      ci_rows[[length(ci_rows) + 1]] <- data.frame(
        classifier = clf, algorithm = cmp, metric = mname,
        point = round(mean(cmp_vec, na.rm = TRUE), 4),
        ci_lo = round(unname(ci_cmp["lo"]), 4),
        ci_hi = round(unname(ci_cmp["hi"]), 4),
        stringsAsFactors = FALSE)
      
      fam <- rbind(fam, data.frame(
        comparator = cmp,
        delta = round(mean(delta, na.rm = TRUE), 4),
        p_raw = two_sided_p(delta),
        stringsAsFactors = FALSE))
    }
    
    # Holm-Bonferroni WITHIN this (classifier x metric) family (6 comparisons)
    fam$p_holm     <- stats::p.adjust(fam$p_raw, method = "holm")
    fam$significance <- sig_star(fam$p_holm)
    fam$classifier <- clf
    fam$metric     <- mname
    test_rows[[length(test_rows) + 1]] <- fam
  }
}

test_tab <- do.call(rbind, test_rows)
ci_tab   <- do.call(rbind, ci_rows)

## ---- 4. Order columns & write outputs -------------------------------------
test_tab <- test_tab[, c("classifier", "metric", "comparator",
                         "delta", "p_raw", "p_holm", "significance")]
test_tab$p_raw  <- round(test_tab$p_raw, 4)
test_tab$p_holm <- round(test_tab$p_holm, 4)

out_test <- file.path(OUT_DIR, "paired_bootstrap_p.csv")
out_ci   <- file.path(OUT_DIR, "paired_bootstrap_ci.csv")
write.csv(test_tab, out_test, row.names = FALSE)
write.csv(ci_tab,   out_ci,   row.names = FALSE)

## ---- 5. Console report ----------------------------------------------------
cat("\n===== Paired bootstrap test + Holm-Bonferroni =====\n")
cat(sprintf("Reference method : %s\n", REF))
cat(sprintf("Comparators      : %s\n", paste(comparators, collapse = ", ")))
cat(sprintf("Classifiers      : %s\n", paste(classifiers, collapse = ", ")))
cat(sprintf("Method           : %s\n", BOOT_NAME))
cat("CI               : percentile 95% (2.5/97.5), truncated to feasible range\n")
cat("p definition     : delta = ML-RUSMOTE - comparator; p = min((1+2*min(#{d<=0},#{d>=0}))/(B+1), 1)\n")
cat("Holm family      : (classifier x metric); 6 comparisons per family\n\n")

cat("----- Significance summary (Holm-adjusted) -----\n")
print(table(test_tab$classifier, test_tab$metric, test_tab$significance))

cat("\n----- Significant comparisons (Holm p < 0.05) -----\n")
sig <- test_tab[test_tab$p_holm < ALPHA, ]
if (nrow(sig) == 0) {
  cat("None.\n")
} else {
  print(sig[order(sig$p_holm), ], row.names = FALSE)
}

cat("\nAll results written to:\n  ",
    normalizePath(out_test), "\n  ", normalizePath(out_ci), "\n", sep = "")
