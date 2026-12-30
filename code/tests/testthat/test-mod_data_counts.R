library(testthat)
library(tibble)
library(dplyr)

source(here::here("code", "mod_data_counts.R"))

test_that("mod_data_counts counts rows and distinct dataset_id values from mod$data", {
  mod <- list(data = tibble(
    dataset_id = c("d1", "d1", "d2"),
    y = c(0.1, 0.2, 0.3)
  ))

  result <- mod_data_counts(mod)

  expect_equal(result$n_trials, 3)
  expect_equal(result$n_datasets, 2)
})

test_that("mod_data_counts fails loudly when mod$data has no dataset_id column", {
  mod <- list(data = tibble(y = c(0.1, 0.2)))

  expect_error(mod_data_counts(mod), "dataset_id")
})
