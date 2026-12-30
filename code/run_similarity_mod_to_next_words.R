library(brms)
library(ordbetareg)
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
# Priors now on logit scale (ordbeta uses logit link)
# logit(0.72) ≈ 0.94, so intercept around 1
p_beta_sim <- prior_string("normal(0, 0.5)", class = "b")
p_sd_sim <- prior_string("normal(0, 0.5)", class = "sd")
p_intercept_sim <- prior_string("normal(1, 1.5)", class = "Intercept")

# ordbetareg drops its own cutpoint prior when manual_prior is given, which
# left the cutpoints flat. With no similarities of exactly 0, the zero
# cutpoint then drifted (to about -88 in the v13.4 divergence fit) and the
# divergence fits did not converge. This restores the package's default prior:
# Dirichlet(1, 1, 1) on the induced probabilities of 0, (0, 1) and 1.
p_cutzero_sim <- prior_string("induced_dirichlet([1, 1, 1]', 0, 1, cutzero, cutone)", class = "cutzero")
p_cutone_sim <- prior_string("induced_dirichlet([1, 1, 1]', 0, 2, cutzero, cutone)", class = "cutone")

sim_priors <- c(p_intercept_sim, p_beta_sim, p_sd_sim, p_cutzero_sim, p_cutone_sim)

# Identical descriptions have a similarity of 1, but rounding error leaves many a
# hair above or below it. Any value above 1 makes ordbetareg stretch the data
# from its observed range to 0-1, and values just below 1 are not treated as
# exact matches. The next closest real similarity is about 3e-4 below 1.
rounding_tolerance <- 1e-9

sims_for_model <- read_rds(here("cached_model_files/data_for_mods/sims_for_model.rds")) |>
  filter(stage_num == 1) |>
  mutate(
    log_round_num = log(round_num),
    sim = if_else(abs(sim - 1) < rounding_tolerance, 1, sim)
  )

stopifnot(
  "similarities must be non-missing and between 0 and 1" =
    !anyNA(sims_for_model$sim) && all(sims_for_model$sim >= 0 & sims_for_model$sim <= 1)
)

to_next_words_data <- sims_for_model |>
  filter(sim_type == "to_next", !is.na(log_words_earlier), !is.na(log_words_later))

# pool earlier+later so they share one mean/SD -- keeps a real earlier-vs-later
# difference visible instead of erasing it via independent centering
pooled_log_words <- c(to_next_words_data$log_words_earlier, to_next_words_data$log_words_later)
pooled_mean <- mean(pooled_log_words)
pooled_sd <- sd(pooled_log_words)

to_next_words_data <- to_next_words_data |>
  mutate(
    log_words_earlier_z = (log_words_earlier - pooled_mean) / pooled_sd,
    log_words_later_z = (log_words_later - pooled_mean) / pooled_sd
  )

stopifnot(
  "log_words_earlier_z/log_words_later_z have non-finite values" =
    all(is.finite(to_next_words_data$log_words_earlier_z), is.finite(to_next_words_data$log_words_later_z))
)

to_next_words_mod <- ordbetareg(
  sim ~ log_round_num * log_words_earlier_z * log_words_later_z +
    (log_round_num || dataset_id / condition_id),
  manual_prior = sim_priors,
  file = here("cached_model_files/mods/to_next_words_mod.rds"),
  file_refit = "on_change",
  data = to_next_words_data
)

stopifnot(
  "ordbetareg changed the similarities before fitting" =
    isTRUE(all.equal(as.numeric(to_next_words_mod$data$sim), to_next_words_data$sim, tolerance = 1e-12))
)

max_rhat <- max(rhat(to_next_words_mod), na.rm = TRUE)
n_divergent <- sum(nuts_params(to_next_words_mod, pars = "divergent__")$Value)
cat("max R-hat:", max_rhat, " divergent transitions:", n_divergent, "\n")
stopifnot(
  "fit has not converged (R-hat above 1.01)" = max_rhat < 1.01,
  "fit has divergent transitions" = n_divergent == 0
)
