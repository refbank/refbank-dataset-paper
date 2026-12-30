library(testthat)
library(dplyr)

source(here::here("code", "re_fit_check.R"))

test_that("run_re_fit_checks_all runs check_fn on every model file, keyed by filename", {
  tmp <- withr::local_tempdir()
  writeLines("a", file.path(tmp, "diverge_mod.rds"))
  writeLines("b", file.path(tmp, "to_next_mod.rds"))

  result <- run_re_fit_checks_all(
    tmp,
    read_fn = \(path) basename(path),
    check_fn = \(mod, ...) paste0("checked:", mod)
  )

  expect_equal(
    result,
    list(diverge_mod = "checked:diverge_mod.rds", to_next_mod = "checked:to_next_mod.rds")
  )
})

test_that("run_re_fit_checks_all does not descend into subdirectories", {
  tmp <- withr::local_tempdir()
  writeLines("a", file.path(tmp, "diverge_mod.rds"))
  dir.create(file.path(tmp, "predicted"))
  writeLines("nested", file.path(tmp, "predicted", "diverge_mod.rds"))

  result <- run_re_fit_checks_all(
    tmp,
    read_fn = \(path) basename(path),
    check_fn = \(mod, ...) mod
  )

  expect_equal(names(result), "diverge_mod")
})

test_that("run_re_fit_checks_all passes extra arguments through to check_fn", {
  tmp <- withr::local_tempdir()
  writeLines("a", file.path(tmp, "acc_mod.rds"))

  result <- run_re_fit_checks_all(
    tmp,
    read_fn = \(path) basename(path),
    check_fn = \(mod, ndraws) paste0(mod, ":", ndraws),
    ndraws = 200
  )

  expect_equal(result$acc_mod, "acc_mod.rds:200")
})

test_that("run_re_fit_checks_all fails loudly when mods_dir has no .rds files", {
  tmp <- withr::local_tempdir()

  expect_error(
    run_re_fit_checks_all(tmp, read_fn = identity, check_fn = identity),
    "no \\.rds model files found"
  )
})
