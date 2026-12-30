library(dplyr)
library(readr)
library(here)

source(here("code", "re_fit_check.R"))

# Reuses the per-(dataset_id, condition_id, round_num, ...) prediction grids
# already saved by code/save_preds.R instead of calling fitted() with
# re_formula = NULL fresh -- that call builds a draws x rows matrix that
# OOM-kills locally on the larger cached models. Models without a saved grid,
# or with a multinomial (cbind(...)) response like the two POS models, are
# skipped: group_fit_discrepancy() assumes a single scalar response, and a
# multinomial model's first response column alone isn't a meaningful
# comparison.
mods_dir <- here("cached_model_files", "mods")
predicted_dir <- file.path(mods_dir, "predicted")

model_files <- list.files(mods_dir, pattern = "\\.rds$", full.names = TRUE)
stopifnot("no .rds model files found in mods_dir" = length(model_files) > 0)

total_flagged <- 0
n_checked <- 0

for (path in model_files) {
  model_name <- tools::file_path_sans_ext(basename(path))
  predicted_path <- file.path(predicted_dir, basename(path))

  cat("\n====", model_name, "====\n")

  if (!file.exists(predicted_path)) {
    cat("skipped -- no saved predictions at", predicted_path, "\n")
    next
  }

  predicted <- read_rds(predicted_path)
  if (".category" %in% names(predicted)) {
    cat("skipped -- multinomial model, not supported by this diagnostic\n")
    next
  }

  mod <- read_rds(path)
  flagged <- check_re_fit_from_predictions(mod, predicted) |> filter(is_outlier)
  n_checked <- n_checked + 1

  if (nrow(flagged) == 0) {
    cat("no outlier groups flagged\n")
  } else {
    total_flagged <- total_flagged + nrow(flagged)
    print(flagged, n = Inf)
  }
}

cat("\n", total_flagged, "outlier group(s) flagged across", n_checked, "checked models\n")
