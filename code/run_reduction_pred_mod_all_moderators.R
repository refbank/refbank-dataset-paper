library(brms)
library(loo)
library(here)
library(dplyr)
library(readr)
library(cmdstanr)
local({
  versions <- sort(list.files(path.expand("~/.cmdstan"), pattern = "^cmdstan-", full.names = TRUE))
  if (length(versions) == 0) stop("No CmdStan installation found in ~/.cmdstan")
  set_cmdstan_path(versions[length(versions)])
})
options(
  brms.backend = "cmdstanr",
  mc.cores = 4,
  brms.chains = 4,
  brms.iter = 2000,
  brms.threads = threading(6)
)

p_beta <- prior_string("normal(0,.5)", class = "b")
p_sd <- prior_string("normal(0,.5)", class = "sd")
p_intercept_logscale <- prior_string("normal(2,.5)", class = "Intercept")

log_dv_priors <- c(p_intercept_logscale, p_beta, p_sd)

per_describer_by_trial <- read_rds(here("cached_model_files/data_for_mods/per_describer_for_model.rds"))

# One option set size per condition: the most common size in its stage 1 trials.
# Hawkins 2026 shows 36 images in rounds 1 and 8 and 18 in rounds 2-7. With
# per-trial sizes, the model reads the levelling-off at round 8 as an effect of
# 36 options. Only its 18 repeated images are modelled, so it is coded as 18.
condition_option_set_size <- per_describer_by_trial |>
  filter(stage_num == 1) |>
  count(dataset_id, condition_id, option_set_size) |>
  group_by(dataset_id, condition_id) |>
  filter(n == max(n)) |>
  ungroup()

stopifnot(
  "a condition has two equally common stage 1 option set sizes" =
    !anyDuplicated(condition_option_set_size |> select(dataset_id, condition_id))
)

datasets_with_recoded_size <- per_describer_by_trial |>
  filter(stage_num == 1) |>
  inner_join(condition_option_set_size |> select(dataset_id, condition_id, condition_size = option_set_size),
    by = c("dataset_id", "condition_id")
  ) |>
  filter(option_set_size != condition_size) |>
  distinct(dataset_id) |>
  pull(dataset_id)

stopifnot(
  "option set size recoding should change only Hawkins 2026" =
    identical(datasets_with_recoded_size, "hawkins2026_fmri")
)

per_describer_for_model <- per_describer_by_trial |>
  select(-option_set_size) |>
  left_join(condition_option_set_size |> select(dataset_id, condition_id, option_set_size),
    by = c("dataset_id", "condition_id")
  ) |>
  left_join(
    read_rds(here("cached_model_files/data_for_mods/condition_preds.rds")) |>
      select(dataset_id, condition_id, population, partner_constancy),
    by = c("dataset_id", "condition_id")
  ) |>
  mutate(
    log_n_players = log(n_players),
    log_option_set_size = log(option_set_size),
    image_type = factor(image_type, levels = c("tangram", "fribble", "photograph", "line drawing")),
    backchannel_bin = factor(if_else(backchannel == "full", "full", "restricted"), levels = c("full", "restricted")),
    feedback_bin = factor(if_else(feedback == "full", "full", "restricted"), levels = c("full", "restricted")),
    modality_bin = factor(if_else(modality == "written", "written", "oral"), levels = c("written", "oral")),
    population_bin = factor(if_else(population == "adult", "adult", "child"), levels = c("adult", "child"))
  )

stopifnot(
  "moderator recoding introduced NAs in the modeling sample" =
    per_describer_for_model |>
      filter(stage_num == 1, !is.na(log_words)) |>
      summarise(across(
        c(backchannel_bin, feedback_bin, modality_bin, population_bin, image_type),
        \(x) all(!is.na(x))
      )) |>
      unlist() |>
      all()
)

# we care about each moderator's interaction with round_num (does it change the
# rate of reduction), not its intercept (does it change overall verbosity) --
# so every moderator enters only via its interaction with log_round_num.
# backchannel_bin and modality_bin enter separately, without a
# backchannel x modality interaction: no oral condition has restricted
# backchannel, so that interaction isn't estimable.


# it doesn't make sense to do partner constancy when we filter to stage 1 --
# where all partner in-constancy is by definition after a stage change

per_describer_for_model |>
  filter(stage_num == 1, !is.na(log_words)) |>
  count(image_type, backchannel_bin, feedback_bin, modality_bin, population_bin) |>
  print(n = Inf)

red_mod_log_log_all_moderators <- brm(
  log_words ~ log_round_num +
    log_round_num:(log_n_players + log_option_set_size +
      role_constancy + population_bin +
      feedback_bin + backchannel_bin + modality_bin) +
    (log_round_num || dataset_id / condition_id),
  file = here("cached_model_files/mods/red_mod_log_log_all_moderators.rds"),
  file_refit = "on_change",
  prior = log_dv_priors,
  save_pars = save_pars(all = TRUE),
  # with the default max_treedepth = 10, 1,033 of 4,000 post-warmup
  # transitions hit the limit
  control = list(max_treedepth = 15),
  data = per_describer_for_model |> filter(!is.na(log_words)) |> filter(stage_num == 1)
)
