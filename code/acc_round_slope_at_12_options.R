library(tidyverse)
library(brms)
library(tidybayes)
library(here)

# The accuracy model (code/run_accuracy_mods.R) uses uncentred option_set_size,
# so its b_log_round_num is the round slope at 0 image options, which no
# dataset has. The manuscript's Figure 2A shows the 12-option fit line, so we
# report the round slope at 12 options, computed from the saved fit's draws
# rather than by refitting with option_set_size centred at 12.

mod_loc <- "cached_model_files/mods"
reference_option_set_size <- 12

acc_mod <- read_rds(here(mod_loc, "acc_mod_log_rep.rds"))

stopifnot(
  "acc_mod_log_rep.rds is not the log_round_num * option_set_size model this script assumes" =
    all(c("b_log_round_num", "b_log_round_num:option_set_size") %in% variables(acc_mod))
)

# Same summary convention as save_summary() in save_preds.R (mean and 95%
# quantile interval on the log-odds scale; the manuscript exponentiates).
acc_mod |>
  spread_draws(b_log_round_num, `b_log_round_num:option_set_size`) |>
  mutate(.value = b_log_round_num + reference_option_set_size * `b_log_round_num:option_set_size`) |>
  mean_qi(.value) |>
  transmute(
    Term = str_c("log_round_num_at_", reference_option_set_size, "_options"),
    Estimate = .value,
    lower = .lower,
    upper = .upper
  ) |>
  write_rds(here(mod_loc, "summary", str_c("acc_round_slope_at_", reference_option_set_size, "_options.rds")))
