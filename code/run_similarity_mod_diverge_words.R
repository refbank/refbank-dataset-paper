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

sims_for_model <- read_rds(here("cached_model_files/data_for_mods/sims_for_model.rds")) |>
  filter(stage_num == 1) |>
  mutate(log_round_num = log(round_num))

diverge_words_data <- sims_for_model |>
  filter(sim_type == "diverge", !is.na(log_words)) |>
  mutate(log_words_z = as.numeric(scale(log_words)))

stopifnot("log_words_z has non-finite values" = all(is.finite(diverge_words_data$log_words_z)))

diverge_words_mod <- ordbetareg(
  sim ~ log_round_num * log_words_z + (log_round_num || dataset_id / condition_id),
  manual_prior = sim_priors,
  file = here("cached_model_files/mods/diverge_words_mod.rds"),
  file_refit = "on_change",
  data = diverge_words_data
)

max_rhat <- max(rhat(diverge_words_mod), na.rm = TRUE)
n_divergent <- sum(nuts_params(diverge_words_mod, pars = "divergent__")$Value)
cat("max R-hat:", max_rhat, " divergent transitions:", n_divergent, "\n")
stopifnot(
  "fit has not converged (R-hat above 1.01)" = max_rhat < 1.01,
  "fit has divergent transitions" = n_divergent == 0
)
