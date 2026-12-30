library(testthat)
library(tibble)
library(dplyr)

source(here::here("code", "re_fit_check.R"))

# minimal stand-in for a brmsfit: only carries the two fields
# resolve_response_var()/resolve_group_vars() actually read (formula, data),
# with the real S3 class so inherits(mod, "brmsfit") checks pass. This lets
# the decision logic (response_var/group_vars resolution) be unit tested
# without a real fitted posterior -- ranef()-based group_vars auto-detection
# and fitted()-based prediction genuinely need one and are covered instead by
# the integration tests in test-re_fit_check-integration.R.
fake_brmsfit <- function(formula, data) {
  structure(list(formula = list(formula = formula), data = data), class = "brmsfit")
}

test_that("resolve_response_var auto-detects the response from mod$formula when not given", {
  mod <- fake_brmsfit(sim ~ log_round_num, tibble(sim = 0.5, log_round_num = 0))

  expect_equal(resolve_response_var(mod, response_var = NULL), "sim")
})

test_that("resolve_response_var uses the explicit response_var without consulting the formula", {
  mod <- fake_brmsfit(sim ~ log_round_num, tibble(sim = 0.5, other_col = 0.5))

  expect_equal(resolve_response_var(mod, response_var = "other_col"), "other_col")
})

test_that("resolve_response_var fails loudly when mod is not a brmsfit", {
  expect_error(resolve_response_var(list(), response_var = NULL), "brmsfit")
})

test_that("resolve_response_var fails loudly when the auto-detected response isn't a column in mod$data", {
  mod <- fake_brmsfit(sim ~ log_round_num, tibble(log_round_num = 0)) # no sim column

  expect_error(resolve_response_var(mod, response_var = NULL), "response variable")
})

test_that("resolve_group_vars wraps an explicit scalar vector into a list keyed by its colon-joined name", {
  result <- resolve_group_vars(mod = NULL, group_vars = c("dataset_id", "condition_id"))

  expect_equal(result, list("dataset_id:condition_id" = c("dataset_id", "condition_id")))
})

test_that("resolve_group_vars leaves an explicit named list as-is", {
  explicit <- list(dataset_id = "dataset_id", "dataset_id:condition_id" = c("dataset_id", "condition_id"))

  result <- resolve_group_vars(mod = NULL, group_vars = explicit)

  expect_equal(result, explicit)
})

test_that("group_fit_discrepancy computes raw vs fitted means per group", {
  data <- tibble(
    grp = c("a", "a", "a", "b", "b", "b"),
    y = c(0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
    yhat = c(0.5, 0.5, 0.5, 0.9, 0.9, 0.9)
  )

  result <- group_fit_discrepancy(data, response = "y", fitted = "yhat", groups = "grp")

  a_row <- result |> filter(grp == "a")
  b_row <- result |> filter(grp == "b")

  expect_equal(a_row$raw_mean, 0.5)
  expect_equal(a_row$fitted_mean, 0.5)
  expect_equal(a_row$discrepancy, 0)

  expect_equal(b_row$raw_mean, 0.5)
  expect_equal(b_row$fitted_mean, 0.9)
  expect_equal(b_row$discrepancy, 0.4, tolerance = 1e-8)
})

test_that("group_fit_discrepancy sorts groups by descending absolute discrepancy", {
  data <- tibble(
    grp = c("small_gap", "small_gap", "big_gap", "big_gap", "no_gap", "no_gap"),
    y = c(0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
    yhat = c(0.55, 0.55, 0.9, 0.9, 0.5, 0.5)
  )

  result <- group_fit_discrepancy(data, response = "y", fitted = "yhat", groups = "grp")

  expect_equal(result$grp, c("big_gap", "small_gap", "no_gap"))
})

test_that("group_fit_discrepancy flags groups whose discrepancy is a robust outlier", {
  # nine groups with a small, similar discrepancy, one group with a much larger one
  typical_grp <- paste0("typical_", 1:9)
  data <- tibble(
    grp = c(rep(typical_grp, each = 2), "outlier", "outlier"),
    y = 0.5,
    yhat = c(rep(c(0.52, 0.48, 0.51, 0.49, 0.50), length.out = 18), 0.95, 0.95)
  )

  result <- group_fit_discrepancy(data, response = "y", fitted = "yhat", groups = "grp")

  expect_true(result |> filter(grp == "outlier") |> pull(is_outlier))
  expect_false(any(result |> filter(grp != "outlier") |> pull(is_outlier)))
})

test_that("group_fit_discrepancy supports multiple grouping columns (nested groups)", {
  data <- tibble(
    dataset = c("d1", "d1", "d2", "d2"),
    cond = c("c1", "c1", "c2", "c2"),
    y = c(0.5, 0.5, 0.5, 0.5),
    yhat = c(0.5, 0.5, 0.8, 0.8)
  )

  result <- group_fit_discrepancy(data, response = "y", fitted = "yhat", groups = c("dataset", "cond"))

  expect_equal(nrow(result), 2)
  expect_setequal(names(result), c("dataset", "cond", "n", "raw_mean", "fitted_mean", "discrepancy", "abs_discrepancy", "is_outlier"))
})

test_that("group_fit_discrepancy does not flag outliers when there is no variation to compare against", {
  data <- tibble(
    grp = c("a", "a", "b", "b"),
    y = c(0.5, 0.5, 0.5, 0.5),
    yhat = c(0.5, 0.5, 0.5, 0.5)
  )

  result <- group_fit_discrepancy(data, response = "y", fitted = "yhat", groups = "grp")

  expect_false(any(result$is_outlier))
})

test_that("group_fit_discrepancy_from_predictions joins a per-round prediction grid onto raw rows by matching columns", {
  data <- tibble(
    dataset_id = c("d1", "d1", "d1", "d2", "d2"),
    condition_id = c(1, 1, 1, 2, 2),
    round_num = c(1, 2, 3, 1, 2),
    y = c(0.4, 0.5, 0.6, 0.5, 0.5)
  )
  predicted <- tibble(
    dataset_id = c("d1", "d1", "d1", "d2", "d2"),
    condition_id = c(1, 1, 1, 2, 2),
    round_num = c(1, 2, 3, 1, 2),
    mean = c(0.4, 0.5, 0.6, 0.9, 0.9)
  )

  result <- group_fit_discrepancy_from_predictions(data, response = "y", predicted = predicted)

  d1_row <- result |> filter(dataset_id == "d1")
  d2_row <- result |> filter(dataset_id == "d2")

  expect_equal(d1_row$discrepancy, 0, tolerance = 1e-8)
  expect_equal(d2_row$discrepancy, 0.4, tolerance = 1e-8)
})

test_that("group_fit_discrepancy_from_predictions matches on every grid column, not just dataset/condition/round", {
  # d1's two option_set_size groups have different predicted means; a join
  # that ignored option_set_size would either mismatch rows or duplicate them
  data <- tibble(
    dataset_id = c("d1", "d1"),
    condition_id = c(1, 1),
    round_num = c(1, 1),
    option_set_size = c(4, 12),
    y = c(0.5, 0.5)
  )
  predicted <- tibble(
    dataset_id = c("d1", "d1"),
    condition_id = c(1, 1),
    round_num = c(1, 1),
    option_set_size = c(4, 12),
    mean = c(0.5, 0.9)
  )

  result <- group_fit_discrepancy_from_predictions(data, response = "y", predicted = predicted)

  expect_equal(nrow(result), 1)
  expect_equal(result$n, 2)
  expect_equal(result$fitted_mean, 0.7, tolerance = 1e-8)
})

test_that("group_fit_discrepancy_from_predictions joins on columns shared with data, ignoring grid-only columns like round_num", {
  # mirrors real brms model data: brm() only keeps formula variables (here,
  # log_round_num), but save_preds.R adds a derived round_num column to the
  # grid for plotting -- round_num should be dropped from the join, not
  # treated as a missing required column.
  data <- tibble(
    dataset_id = c("d1", "d1"),
    condition_id = c(1, 1),
    log_round_num = c(log(1), log(2)),
    y = c(0.4, 0.6)
  )
  predicted <- tibble(
    dataset_id = c("d1", "d1"),
    condition_id = c(1, 1),
    log_round_num = c(log(1), log(2)),
    round_num = c(1, 2),
    mean = c(0.4, 0.6)
  )

  result <- group_fit_discrepancy_from_predictions(data, response = "y", predicted = predicted)

  expect_equal(result$discrepancy, 0, tolerance = 1e-8)
})

test_that("group_fit_discrepancy_from_predictions drops a shared column from the join if it's entirely NA in the grid's condition-level rows", {
  # mirrors save_preds.R's acc_mod_log_rep grid: per-condition rows never
  # varied option_set_size in the group_by(), so it's structurally NA there
  # even though it's a real predictor with real values in the raw data and
  # in the grid's separate marginal/overall row (dataset_id NA).
  data <- tibble(
    dataset_id = c("d1", "d1"),
    condition_id = c(1, 1),
    log_round_num = c(log(1), log(1)),
    option_set_size = c(4, 12),
    y = c(0.4, 0.6)
  )
  predicted <- tibble(
    dataset_id = c("d1", NA),
    condition_id = c(1, NA),
    log_round_num = c(log(1), log(1)),
    option_set_size = c(NA, 8),
    mean = c(0.5, 0.5)
  )

  result <- group_fit_discrepancy_from_predictions(data, response = "y", predicted = predicted)

  expect_equal(result$fitted_mean, 0.5, tolerance = 1e-8)
  expect_equal(result$raw_mean, 0.5, tolerance = 1e-8)
})

test_that("group_fit_discrepancy_from_predictions fails loudly when the grid is missing required columns", {
  data <- tibble(dataset_id = "d1", condition_id = 1, round_num = 1, y = 0.5)
  predicted <- tibble(dataset_id = "d1", condition_id = 1, round_num = 1) # no mean column

  expect_error(
    group_fit_discrepancy_from_predictions(data, response = "y", predicted = predicted),
    "mean"
  )
})

test_that("group_fit_discrepancy_from_predictions fails loudly when the grid does not cover every raw row", {
  data <- tibble(
    dataset_id = c("d1", "d1"),
    condition_id = c(1, 1),
    round_num = c(1, 2),
    y = c(0.5, 0.5)
  )
  predicted <- tibble(
    dataset_id = "d1",
    condition_id = 1,
    round_num = 1, # round 2 missing from the grid
    mean = 0.5
  )

  expect_error(
    group_fit_discrepancy_from_predictions(data, response = "y", predicted = predicted),
    "does not cover"
  )
})
