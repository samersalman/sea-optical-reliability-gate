# Revision 3, post hoc and exploratory: acquisition descriptors by domain and their association with U-Net failure.
# Run r3_optical.py first. Nothing here changes the locked gate, cutoffs or failure threshold.
#   Rscript revision3/r3_stats.R
HERE <- dirname(normalizePath(gsub("~+~", " ", sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1]), fixed = TRUE)))
V1_DIR <- Sys.getenv("OPTICS_V1", unset = normalizePath(file.path(HERE, "..", "v1"), mustWork = FALSE))
OUT <- file.path(HERE, "out")
Sys.setenv(OPTICS_V1 = V1_DIR)
for (f in c("00_setup.R", "01_load.R", "results_lib.R", "stats_lib.R")) source(file.path(V1_DIR, "R", f))
wcsv <- function(df, name) utils::write.csv(df, file.path(OUT, paste0(name, ".csv")), row.names = FALSE)
B <- CFG$statistics$bootstrap_resamples
SEED <- CFG$seeds$bootstrap
CORES <- boot_cores()
lock <- read_lock(p("config", "analysis_lock.yaml"))
verify_lock_hashes(lock)
THR <- lock_failure_threshold(lock)

des <- as.data.frame(arrow::read_parquet(file.path(OUT, "r3_descriptors.parquet")))
pred <- rbind(as.data.frame(read_eval_frames(p("derived"), "center1_labeled", "unet"))[, c("frame_id", "patient_id", "domain", "iou")],
              as.data.frame(read_eval_frames(p("derived"), "center2_labeled", "unet"))[, c("frame_id", "patient_id", "domain", "iou")])
man <- as.data.frame(arrow::read_parquet(p("derived", "manifest.parquet"), col_select = c("frame_id", "file_format")))
d <- merge(merge(pred, des, by = "frame_id"), man, by = "frame_id")
d$fail <- as.integer(d$iou < THR)
d$external <- as.integer(d$domain == "D3")
stopifnot(nrow(d) == 10659, sum(d$fail[d$external == 0]) == 1293, sum(d$fail[d$external == 1]) == 109)
d$log_fine_detail <- log(d$fine_detail_share)
d$log_noise <- log(d$noise_sigma)

DESC <- c("mean_r", "mean_g", "mean_b", "chroma_r", "chroma_g", "chroma_b", "log_rg", "log_bg",
          "lum_centre", "lum_middle", "lum_rim", "rim_to_centre", "fine_detail_share", "noise_sigma")
q <- function(x) stats::quantile(x, c(0.5, 0.25, 0.75), names = FALSE)
dom <- do.call(rbind, lapply(DESC, function(m) do.call(rbind, lapply(c("D1", "D2", "D3"), function(k) {
  v <- q(d[[m]][d$domain == k])
  data.frame(descriptor = m, domain = k, n_frames = sum(d$domain == k), median = v[1], q1 = v[2], q3 = v[3])
}))))
wcsv(dom, "s11_descriptors_by_domain")

sep_stat <- function(x) vapply(DESC, function(m) auroc_fail(x[[m]], x$external), numeric(1))
sep <- cluster_boot(d, B = B, seed = SEED, stat_fn = sep_stat, cores = CORES)$ci
wcsv(sep, "s11_center_separation")

ASSOC <- c("chroma_r", "chroma_g", "chroma_b", "log_rg", "log_bg", "lum_centre", "lum_rim", "rim_to_centre",
           "log_fine_detail", "log_noise")
assoc <- do.call(rbind, lapply(ASSOC, function(m) {
  x <- d[[m]]
  d$z <- (x - mean(x[d$external == 0])) / stats::sd(x[d$external == 0])
  fit <- stats::glm(fail ~ z * external, data = d, family = stats::binomial())
  V <- sandwich::vcovCL(fit, cluster = d$patient_id)
  b <- stats::coef(fit)
  se_int <- sqrt(V["z:external", "z:external"])
  ext_lin <- b[["z"]] + b[["z:external"]]
  se_ext <- sqrt(V["z", "z"] + V["z:external", "z:external"] + 2 * V["z", "z:external"])
  data.frame(descriptor = m,
             or_dev = exp(b[["z"]]), or_dev_lo = exp(b[["z"]] - 1.96 * sqrt(V["z", "z"])), or_dev_hi = exp(b[["z"]] + 1.96 * sqrt(V["z", "z"])),
             or_ext = exp(ext_lin), or_ext_lo = exp(ext_lin - 1.96 * se_ext), or_ext_hi = exp(ext_lin + 1.96 * se_ext),
             p_interaction = 2 * stats::pnorm(-abs(b[["z:external"]] / se_int)))
}))
wcsv(assoc, "s11_associations")

d1 <- d[d$domain == "D1", ]
fmt <- do.call(rbind, lapply(DESC, function(m) {
  a <- q(d1[[m]][d1$file_format == "jpg"]); b <- q(d1[[m]][d1$file_format == "png"])
  data.frame(descriptor = m, jpg_n = sum(d1$file_format == "jpg"), jpg_median = a[1], jpg_q1 = a[2], jpg_q3 = a[3],
             png_n = sum(d1$file_format == "png"), png_median = b[1], png_q1 = b[2], png_q3 = b[3])
}))
wcsv(fmt, "s11_d1_file_format")
writeLines(utils::capture.output(utils::sessionInfo()), file.path(OUT, "r3_r_sessioninfo.txt"))
cat("done\n")
