# Session 2 (R): Separate Songs-Only (n=7,449) vs. Calls-Only (n=7,835)
# Data Scarcity vs. Sister-Species Divergence (RQ2) & Perch 2.0 Confound / Leakage Audit.

source("analysis/scripts/_common.R")

suppressPackageStartupMessages({
  library(arrow)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(ggplot2)
  library(patchwork)
  library(scales)
})

cat("=== Session 2 (Songs vs. Calls Separate): Audits & Figures ===\n")

master <- read_parquet("analysis/cache/master_species.parquet") |> as_tibble()
sc_meta <- read_parquet("analysis/cache/song_call_clip_meta.parquet") |> as_tibble()
m_songs <- read_parquet("analysis/cache/session2_songs_metrics.parquet") |> as_tibble()
m_calls <- read_parquet("analysis/cache/session2_calls_metrics.parquet") |> as_tibble()

master <- master |> left_join(sc_meta, by = "species_idx")

SC_COLORS <- c("Songs" = "#1f78b4", "Calls" = "#d95f02")

build_layer_df <- function(m_layer, layer_label) {
  # Map 0-based local neighbor indices to global species_idx
  sp_vec <- m_layer$species_idx
  nn1_sp <- sp_vec[m_layer$nn1_neighbor_local_idx + 1L]
  xfam1_sp <- sp_vec[m_layer$xfam1_neighbor_local_idx + 1L]

  df <- m_layer |>
    mutate(
      nn1_species_idx = nn1_sp,
      xfam1_species_idx = xfam1_sp
    ) |>
    left_join(master, by = "species_idx") |>
    add_count(genus, name = "genus_size_layer") |>
    add_count(family_sci, name = "family_size_layer") |>
    mutate(
      layer = layer_label,
      n_clips = if (layer_label == "Songs") n_clips_song else n_clips_call,
      solo_frac = if (layer_label == "Songs") solo_frac_song else solo_frac_call,
      target_logit = if (layer_label == "Songs") mean_target_logit_song else mean_target_logit_call,
      genus_complete_layer = (genus_size_layer >= 2L) & !is.na(genus_size_cladetree) & (genus_size_layer >= genus_size_cladetree)
    )

  # Join neighbor metadata for exact country/recordist leakage & indexing verification
  nb_lookup <- master |>
    select(
      nb_sp = species_idx,
      nb_genus = genus,
      nb_family = family_sci,
      nb_country = atlas_country,
      nb_recordist = medoid_recordist
    )

  df <- df |>
    left_join(nb_lookup |> rename_with(~ paste0("nn1_", sub("^nb_", "", .x)), -nb_sp),
              by = c("nn1_species_idx" = "nb_sp")) |>
    left_join(nb_lookup |> rename_with(~ paste0("xfam1_", sub("^nb_", "", .x)), -nb_sp),
              by = c("xfam1_species_idx" = "nb_sp"))

  # Sanity assertions
  stopifnot(all((df$genus == df$nn1_genus) == (df$nn1_same_genus == 1L)))
  stopifnot(all(df$family_sci != df$xfam1_family))

  df <- df |>
    mutate(
      nn1_both_have_country = as.integer(atlas_country != "" & nn1_country != ""),
      nn1_same_country = as.integer(atlas_country != "" & atlas_country == nn1_country),
      xfam1_both_have_country = as.integer(atlas_country != "" & xfam1_country != ""),
      xfam1_same_country = as.integer(atlas_country != "" & atlas_country == xfam1_country),
      nn1_both_have_recordist = as.integer(medoid_recordist != "" & nn1_recordist != ""),
      nn1_same_recordist = as.integer(medoid_recordist != "" & medoid_recordist == nn1_recordist),
      xfam1_both_have_recordist = as.integer(medoid_recordist != "" & xfam1_recordist != ""),
      xfam1_same_recordist = as.integer(medoid_recordist != "" & medoid_recordist == xfam1_recordist)
    )

  cat(sprintf("[%s] n=%d | multi-sp genera=%d | 100%%-complete genera=%d | raw Gen P@1=%.2f%% | raw Fam P@1=%.2f%%\n",
              layer_label, nrow(df), sum(df$genus_size_layer >= 2), sum(df$genus_complete_layer),
              100 * mean(df$nn1_same_genus), 100 * mean(df$nn1_same_family)))
  df
}

df_songs <- build_layer_df(m_songs, "Songs")
df_calls <- build_layer_df(m_calls, "Calls")
layers <- list(Songs = df_songs, Calls = df_calls)

# ==============================================================================
# PART 1: RQ2 Gap Decomposition (Songs vs. Calls)
# ==============================================================================
make_decomp <- function(df, layer_label) {
  subsets <- list(
    "All layer species" = rep(TRUE, nrow(df)),
    "Singleton-in-layer genera (genus_size = 1; impossible)" = df$genus_size_layer == 1L,
    "Multi-species genera in layer (genus_size >= 2)" = df$genus_size_layer >= 2L,
    "100%-complete multi-species genera (Clements 2025)" = df$genus_complete_layer,
    "100%-complete genera with 3 clips" = df$genus_complete_layer & df$n_clips == 3L,
    "100%-complete genera with 3 solo clips" = df$genus_complete_layer & df$n_clips == 3L & !is.na(df$solo_frac) & df$solo_frac == 1
  )
  bind_rows(lapply(names(subsets), function(nm) {
    idx <- subsets[[nm]]
    gp1 <- mean(df$nn1_same_genus[idx])
    fp1 <- mean(df$nn1_same_family[idx])
    tibble(
      layer = layer_label,
      subset = nm,
      n_species = sum(idx),
      same_genus_p1 = round(100 * gp1, 2),
      non_genus_gap = round(100 * (1 - gp1), 2),
      same_family_p1 = round(100 * fp1, 2)
    )
  }))
}

decomp_sc <- bind_rows(
  make_decomp(df_songs, "Songs"),
  make_decomp(df_calls, "Calls")
)
write_csv(decomp_sc, "analysis/tables/session2_rq2_gap_decomposition_sc.csv")
cat("\n--- RQ2 Gap Decomposition (Songs vs. Calls) ---\n")
print(decomp_sc, n = 20, width = 140)

# ==============================================================================
# PART 2: Clip-Count Stratification (Exact 1, 2, 3 clips)
# ==============================================================================
make_clip_strat <- function(df, layer_label) {
  df_c <- df |>
    filter(n_clips %in% 1:3) |>
    mutate(clip_bin = factor(as.character(n_clips), levels = c("1", "2", "3")))

  summ_fn <- function(sub, cohort_label) {
    sub |>
      group_by(clip_bin) |>
      summarise(
        layer = layer_label,
        cohort = cohort_label,
        n = n(),
        genus_p1 = mean(nn1_same_genus),
        genus_se = sqrt(genus_p1 * (1 - genus_p1) / n),
        family_p1 = mean(nn1_same_family),
        family_se = sqrt(family_p1 * (1 - family_p1) / n),
        .groups = "drop"
      )
  }

  bind_rows(
    summ_fn(df_c |> filter(genus_size_layer >= 2L), "All multi-species genera"),
    summ_fn(df_c |> filter(genus_complete_layer), "100%-complete genera (Clements 2025)")
  )
}

clip_strat_sc <- bind_rows(
  make_clip_strat(df_songs, "Songs"),
  make_clip_strat(df_calls, "Calls")
) |> relocate(layer, cohort, clip_bin)
write_csv(clip_strat_sc, "analysis/tables/session2_rq2_clip_stratification_sc.csv")
cat("\n--- RQ2 Clip Stratification (1, 2, 3 clips) ---\n")
print(clip_strat_sc, n = 20, width = 130)

# ==============================================================================
# PART 3: Logistic Regressions (Controlling for clips 1-3, logit, clade size, completeness, solo)
# ==============================================================================
run_layer_reg <- function(df, layer_label) {
  df_reg <- df |>
    filter(genus_size_layer >= 2L, n_clips %in% 1:3, !is.na(target_logit), !is.na(solo_frac)) |>
    mutate(
      log_genus_size = log(genus_size_layer),
      log_family_size = log(family_size_layer),
      z_clips = as.numeric(scale(n_clips)),
      z_logit = as.numeric(scale(target_logit)),
      z_solo = as.numeric(scale(solo_frac)),
      complete_gen = as.integer(genus_complete_layer)
    )

  glm_gen <- glm(nn1_same_genus ~ z_clips + z_logit + log_genus_size + complete_gen + z_solo,
                 data = df_reg, family = binomial())
  glm_fam <- glm(nn1_same_family ~ z_clips + z_logit + log_family_size + z_solo,
                 data = df_reg, family = binomial())

  fmt <- function(fit, model_name) {
    as.data.frame(summary(fit)$coefficients) |>
      tibble::rownames_to_column("term") |>
      as_tibble() |>
      rename(estimate = Estimate, std_error = `Std. Error`, z_value = `z value`, p_value = `Pr(>|z|)`) |>
      mutate(
        layer = layer_label,
        model = model_name,
        n = nrow(df_reg),
        odds_ratio = exp(estimate)
      ) |>
      relocate(layer, model, n, term)
  }

  bind_rows(fmt(glm_gen, "Same-Genus P@1"), fmt(glm_fam, "Same-Family P@1"))
}

reg_sc <- bind_rows(
  run_layer_reg(df_songs, "Songs"),
  run_layer_reg(df_calls, "Calls")
)
write_csv(reg_sc, "analysis/tables/session2_logistic_regression_sc.csv")
cat("\n--- Logistic Regressions (Songs vs. Calls) ---\n")
print(reg_sc, n = 30, width = 140)

# ==============================================================================
# PART 4: Perch 2.0 Target Logit Deciles (Songs vs. Calls)
# ==============================================================================
make_logit_deciles <- function(df, layer_label) {
  df |>
    filter(genus_size_layer >= 2L, n_clips %in% 1:3, !is.na(target_logit)) |>
    mutate(logit_decile = ntile(target_logit, 10)) |>
    group_by(logit_decile) |>
    summarise(
      layer = layer_label,
      n = n(),
      mean_logit = mean(target_logit),
      mean_clips = mean(n_clips),
      genus_p1 = mean(nn1_same_genus),
      genus_se = sqrt(genus_p1 * (1 - genus_p1) / n),
      family_p1 = mean(nn1_same_family),
      family_se = sqrt(family_p1 * (1 - family_p1) / n),
      .groups = "drop"
    ) |>
    relocate(layer, logit_decile)
}

logit_deciles_sc <- bind_rows(
  make_logit_deciles(df_songs, "Songs"),
  make_logit_deciles(df_calls, "Calls")
)
write_csv(logit_deciles_sc, "analysis/tables/session2_perch_logit_deciles_sc.csv")
cat("\n--- Perch Target Logit Deciles (Decile 1 vs 10) ---\n")
print(logit_deciles_sc |> filter(logit_decile %in% c(1, 10)), width = 130)

# ==============================================================================
# PART 5: Recording-Site & Recordist Leakage Audit (Songs vs. Calls)
# ==============================================================================
make_leakage <- function(df, layer_label) {
  cnt_freqs <- df |> filter(atlas_country != "") |> count(atlas_country) |> mutate(p = n / sum(n))
  chance_cnt <- sum(cnt_freqs$p^2)

  rec_freqs <- df |> filter(medoid_recordist != "") |> count(medoid_recordist) |> mutate(p = n / sum(n))
  chance_rec <- sum(rec_freqs$p^2)

  df_cnt <- df |> filter(xfam1_both_have_country == 1L)
  df_rec <- df |> filter(xfam1_both_have_recordist == 1L)

  df_cnt_solo <- df_cnt |> filter(!is.na(solo_frac), solo_frac == 1)
  df_cnt_chorus <- df_cnt |> filter(!is.na(solo_frac), solo_frac < 1)

  pt <- prop.test(
    c(sum(df_cnt_solo$xfam1_same_country), sum(df_cnt_chorus$xfam1_same_country)),
    c(nrow(df_cnt_solo), nrow(df_cnt_chorus))
  )
  cat(sprintf("[%s] Solo vs Non-Solo cross-family same-country prop.test p = %.4g\n", layer_label, pt$p.value))

  tibble(
    layer = layer_label,
    metric = c(
      "Cross-family lookalike: Same Country (All)",
      "Cross-family lookalike: Same Country (100% Solo clips)",
      "Cross-family lookalike: Same Country (<100% Solo / Chorus)",
      "Cross-family lookalike: Same Recordist (All)",
      "Top-1 Overall Neighbor: Same Country (All)",
      "Top-1 Overall Neighbor: Same Recordist (All)"
    ),
    n_pairs = c(
      nrow(df_cnt),
      nrow(df_cnt_solo),
      nrow(df_cnt_chorus),
      nrow(df_rec),
      sum(df$nn1_both_have_country == 1L),
      sum(df$nn1_both_have_recordist == 1L)
    ),
    observed_pct = round(100 * c(
      mean(df_cnt$xfam1_same_country),
      mean(df_cnt_solo$xfam1_same_country),
      mean(df_cnt_chorus$xfam1_same_country),
      mean(df_rec$xfam1_same_recordist),
      mean(df$nn1_same_country[df$nn1_both_have_country == 1L]),
      mean(df$nn1_same_recordist[df$nn1_both_have_recordist == 1L])
    ), 3),
    chance_baseline_pct = round(100 * c(
      chance_cnt, chance_cnt, chance_cnt, chance_rec, chance_cnt, chance_rec
    ), 3),
    enrichment_ratio = round(observed_pct / chance_baseline_pct, 2),
    solo_vs_chorus_p = c(NA_real_, pt$p.value, pt$p.value, NA_real_, NA_real_, NA_real_)
  )
}

leakage_sc <- bind_rows(
  make_leakage(df_songs, "Songs"),
  make_leakage(df_calls, "Calls")
)
write_csv(leakage_sc, "analysis/tables/session2_recording_leakage_sc.csv")
cat("\n--- Recording-Site & Recordist Leakage (Songs vs. Calls) ---\n")
print(leakage_sc, n = 20, width = 140)

# ==============================================================================
# PART 6: Publication-Quality SVG Figures
# ==============================================================================
# Figure 2A_sc: Clip Count (1, 2, 3) vs. Accuracy (Songs vs. Calls)
plot_clip <- clip_strat_sc |>
  pivot_longer(cols = c(genus_p1, family_p1), names_to = "level", values_to = "acc") |>
  mutate(
    se = ifelse(level == "genus_p1", genus_se, family_se),
    level = ifelse(level == "genus_p1", "Same-Genus P@1", "Same-Family P@1"),
    layer = factor(layer, levels = c("Songs", "Calls"))
  )

p_clip_sc <- ggplot(plot_clip, aes(x = clip_bin, y = acc, color = layer, fill = layer, linetype = cohort, group = interaction(layer, cohort))) +
  geom_ribbon(aes(ymin = pmax(0, acc - 1.96 * se), ymax = pmin(1, acc + 1.96 * se)), alpha = 0.12, color = NA) +
  geom_line(linewidth = 0.95) +
  geom_point(size = 2.6) +
  facet_wrap(~ level, ncol = 2) +
  scale_y_continuous(labels = percent_format(accuracy = 1)) +
  coord_cartesian(ylim = c(0.15, 0.80)) +
  scale_color_manual(values = SC_COLORS) +
  scale_fill_manual(values = SC_COLORS) +
  labs(
    title = "Clip Scarcity vs. Sister-Species Divergence: Songs-Only vs. Calls-Only (RQ2)",
    subtitle = "Exact 1-3 clips per species in 1,536-D Perch 2.0 space (Songs n=7,449; Calls n=7,835; shaded = 95% CI)",
    x = "Number of Xeno-Canto clips in layer (1-3)",
    y = "Top-1 Nearest-Neighbor Accuracy",
    color = "Layer", fill = "Layer", linetype = "Genus Cohort",
    caption = "Source: Atlas of Birdsong v4 strictly separated by vocalization type (no combined centroids)."
  ) +
  theme_atlas() +
  theme(legend.position = "top")

ggsave("analysis/figures/fig02_clip_count_vs_accuracy_sc.svg", p_clip_sc, width = 10.2, height = 4.9, device = grDevices::svg)

# Figure 2B_sc: Perch Target Logit Confound & Recording-Site Leakage (Songs vs. Calls)
logit_long <- logit_deciles_sc |>
  pivot_longer(cols = c(genus_p1, family_p1), names_to = "metric", values_to = "acc") |>
  mutate(
    metric = ifelse(metric == "genus_p1", "Same-Genus P@1", "Same-Family P@1"),
    layer = factor(layer, levels = c("Songs", "Calls"))
  )

p_logit_sc <- ggplot(logit_long, aes(x = mean_logit, y = acc, color = layer, linetype = metric)) +
  geom_line(linewidth = 0.95) +
  geom_point(size = 2.0) +
  scale_y_continuous(labels = percent_format(accuracy = 1), limits = c(0.15, 0.90)) +
  scale_color_manual(values = SC_COLORS) +
  labs(
    title = "A. Perch Classifier Confidence Confound",
    subtitle = "Deciles of layer-specific mean target logit",
    x = "Mean Perch 2.0 Target Logit (Songs or Calls)",
    y = "Top-1 Accuracy",
    color = "Layer", linetype = "Metric"
  ) +
  theme_atlas() +
  theme(legend.position = "bottom")

leak_plot_sc <- leakage_sc |>
  filter(grepl("Cross-family", metric)) |>
  mutate(
    short_label = recode(
      metric,
      "Cross-family lookalike: Same Country (All)" = "Same Country\n(All)",
      "Cross-family lookalike: Same Country (100% Solo clips)" = "Same Country\n(100% Solo)",
      "Cross-family lookalike: Same Country (<100% Solo / Chorus)" = "Same Country\n(<100% Solo)",
      "Cross-family lookalike: Same Recordist (All)" = "Same Recordist\n(All)"
    ),
    short_label = factor(short_label, levels = c("Same Country\n(All)", "Same Country\n(100% Solo)", "Same Country\n(<100% Solo)", "Same Recordist\n(All)")),
    layer = factor(layer, levels = c("Songs", "Calls"))
  )

p_leak_sc <- ggplot(leak_plot_sc, aes(x = short_label, y = enrichment_ratio, fill = layer)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.64, alpha = 0.9) +
  geom_hline(yintercept = 1, linetype = "dashed", color = "#333333") +
  geom_text(aes(label = sprintf("%.2fx", enrichment_ratio)),
            position = position_dodge(width = 0.72), vjust = -0.35, size = 2.8, fontface = "bold") +
  scale_fill_manual(values = SC_COLORS) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.22))) +
  labs(
    title = "B. Cross-Family Lookalike Leakage",
    subtitle = "Observed / random baseline (dashed = 1.0x)",
    x = NULL, y = "Enrichment Ratio", fill = "Layer"
  ) +
  theme_atlas() +
  theme(legend.position = "bottom")

p_confound_sc <- p_logit_sc + p_leak_sc +
  plot_annotation(
    title = "Perch 2.0 Pretraining & Recording-Site Confound Audit: Songs-Only vs. Calls-Only",
    caption = "Source: Atlas of Birdsong v4 clip metadata (v4_clips.parquet). Songs n=7,449; Calls n=7,835."
  )

ggsave("analysis/figures/fig02_perch_confound_audit_sc.svg", p_confound_sc, width = 11.2, height = 5.0, device = grDevices::svg)

cat("\nSession 2 (Songs vs. Calls) complete!\n")
