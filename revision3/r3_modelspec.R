# Export the locked model objects as plain tables (no refitting). Verifies the lock hashes first.
#   Rscript revision3/r3_modelspec.R
HERE <- dirname(normalizePath(gsub("~+~", " ", sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1]), fixed = TRUE)))
V1_DIR <- Sys.getenv("OPTICS_V1", unset = normalizePath(file.path(HERE, "..", "v1"), mustWork = FALSE))
OUT <- file.path(HERE, "model_spec")
Sys.setenv(OPTICS_V1 = V1_DIR)
for (f in c("00_setup.R", "01_load.R", "results_lib.R", "stats_lib.R")) source(file.path(V1_DIR, "R", f))
dir.create(OUT, showWarnings = FALSE)
lock <- read_lock(p("config", "analysis_lock.yaml"))
verify_lock_hashes(lock)
models <- load_gate_models(lock)

coefs <- function(o, label) {
  if (inherits(o$fit, "glmnet")) {
    m <- as.matrix(stats::coef(o$fit, s = o$lambda))
    data.frame(object = label, term = rownames(m), coefficient = m[, 1], row.names = NULL)
  } else {
    data.frame(object = label, term = names(o$fit$beta), coefficient = unname(o$fit$beta), row.names = NULL)
  }
}
spline <- function(o, label) {
  if (is.null(o$scale)) return(NULL)
  do.call(rbind, lapply(o$spec$features, function(f) data.frame(
    object = label, feature = f, centre = o$scale$centre[[f]], scale = o$scale$scale[[f]],
    knots_z = paste(signif(o$spec$knots[[f]], 15), collapse = ";"),
    boundary_lo_z = o$spec$boundary[[f]][1], boundary_hi_z = o$spec$boundary[[f]][2], row.names = NULL)))
}
final <- list(optical_gate = models$gate, predicted_area = models$area, gate_plus_ensemble = models$stack)
objs <- final
for (kind in names(models$folds)) for (k in names(models$folds[[kind]])) objs[[paste0(kind, "_fold", k)]] <- models$folds[[kind]][[k]]
utils::write.csv(do.call(rbind, Map(coefs, objs, names(objs))), file.path(OUT, "coefficients.csv"), row.names = FALSE)
utils::write.csv(do.call(rbind, Map(spline, objs, names(objs))), file.path(OUT, "spline_spec.csv"), row.names = FALSE)
meta <- do.call(rbind, Map(function(o, n) data.frame(object = n, kind = o$kind,
  lambda = if (is.null(o$lambda)) NA else o$lambda, elastic_net_alpha = if (is.null(o$alpha)) NA else o$alpha,
  saved = if (is.null(o$created)) NA else o$created), objs, names(objs)))
utils::write.csv(meta, file.path(OUT, "objects.csv"), row.names = FALSE)
print(meta)
