library(testthat)
library(dplyr)
library(readr)
library(here)

source(here("code", "re_fit_check.R"))

# Uses the saved prediction grids (cached_model_files/mods/predicted/) rather
# than calling fitted() with re_formula = NULL fresh: that call builds a
# draws x rows matrix that OOM-kills locally on these cached models' full
# datasets. See check_re_fit_from_predictions().

test_that("check_re_fit_from_predictions flags the known misfit conditions in the cached diverge_mod", {
  mod_path <- here("cached_model_files", "mods", "diverge_mod.rds")
  predicted_path <- here("cached_model_files", "mods", "predicted", "diverge_mod.rds")
  skip_if_not(file.exists(mod_path) && file.exists(predicted_path), "diverge_mod.rds or its predictions not present locally (gitignored, fit-dependent)")

  mod <- read_rds(mod_path)
  predicted <- read_rds(predicted_path)
  result <- check_re_fit_from_predictions(mod, predicted)

  # manually identified via raw-data vs in-sample-fitted comparison: these
  # conditions have flat/declining raw data but rising fitted trajectories
  known_misfit_conditions <- c(35, 42, 43, 44, 47, 53, 62, 63)

  flagged <- result |> filter(is_outlier) |> pull(condition_id)

  expect_true(all(known_misfit_conditions %in% flagged))
})

test_that("check_re_fit_from_predictions flags the known misfit conditions in the cached to_next_mod", {
  mod_path <- here("cached_model_files", "mods", "to_next_mod.rds")
  predicted_path <- here("cached_model_files", "mods", "predicted", "to_next_mod.rds")
  skip_if_not(file.exists(mod_path) && file.exists(predicted_path), "to_next_mod.rds or its predictions not present locally (gitignored, fit-dependent)")

  mod <- read_rds(mod_path)
  predicted <- read_rds(predicted_path)
  result <- check_re_fit_from_predictions(mod, predicted)

  # manually identified via raw-data vs in-sample-fitted comparison: these
  # conditions have flatter raw convergence than their fitted trajectories
  known_misfit_conditions <- c(25, 35, 36, 40, 47)

  flagged <- result |> filter(is_outlier) |> pull(condition_id)

  expect_true(all(known_misfit_conditions %in% flagged))
})

# check_re_fit()'s group_vars = NULL branch calls ranef(mod), which needs a
# real fitted posterior -- resolve_group_vars()'s unit tests only cover the
# explicit group_vars branches (see test-re_fit_check.R) and deliberately
# leave this one to be exercised here instead. Restricted to a single model
# (not run_re_fit_checks_all()) because fresh fitted(re_formula = NULL) is
# the OOM-prone path that check_re_fit_from_predictions() exists to avoid;
# one model at ndraws = 200 is fine, twelve of them was not.
test_that("check_re_fit auto-detects dataset_id:condition_id from ranef() and flags the same known misfit conditions as check_re_fit_from_predictions", {
  mod_path <- here("cached_model_files", "mods", "diverge_mod.rds")
  skip_if_not(file.exists(mod_path), "diverge_mod.rds not present locally (gitignored, fit-dependent)")

  mod <- read_rds(mod_path)
  result <- check_re_fit(mod, ndraws = 200)

  condition_table <- result[["dataset_id:condition_id"]]
  expect_true(!is.null(condition_table))

  known_misfit_conditions <- c(35, 42, 43, 44, 47, 53, 62, 63)
  flagged <- condition_table |> filter(is_outlier) |> pull(condition_id)

  expect_true(all(known_misfit_conditions %in% flagged))
})
