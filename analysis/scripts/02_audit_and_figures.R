# Session 2 (R): Projection Fidelity (RQ6), Data Scarcity vs. Sister-Species Divergence (RQ2),
# and Perch 2.0 Pretraining / Recording-Site Confound Audit.

source("analysis/scripts/_common.R")

suppressPackageStartupMessages({
  library(arrow)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(ggplot2)
  library(jsonlite)
  library(aricode)
  library(cluster)
  library(patchwork)
  library(scales)
})

cat("=== Session 2 R Statistical Audits & Figures ===\n")

master <- read_parquet("analysis/cache/master_species.parquet") |> as_tibble()
m_all <- read_parquet("analysis/cache/session2_all_metrics.parquet") |> as_tibble()
m_songs <- read_parquet("analysis/cache/session2_songs_metrics.parquet") |> as_tibble()
m_calls <- read_parquet("analysis/cache/session2_calls_metrics.parquet") |> as_tibble()
umap_fid <- fromJSON("analysis/tables/session2_umap_fidelity.json") |> as_tibble()

df <- master |> left_join(m_all, by = "species_idx")

# ==============================================================================
# PART 1: RQ6 — Projection Fidelity & HDBSCAN Taxonomy Alignment (AMI + Silhouette)
# ==============================================================================
compute_hdbscan_metrics <- function(cluster_vec, order_vec, fam_vec, gen_vec, layer_name, x_vec = NULL, y_vec = NULL) {
  valid <- cluster_vec >= 0
  n_total <- length(cluster_vec)
  n_clustered <- sum(valid)
  n_clusters <- length(unique(cluster_vec[valid]))

  c_int <- as.integer(factor(cluster_vec))
  o_int <- as.integer(factor(order_vec))
  f_int <- as.integer(factor(fam_vec))
  g_int <- as.integer(factor(gen_vec))

  ami_ord_valid <- AMI(c_int[valid], o_int[valid])
  ami_fam_valid <- AMI(c_int[valid], f_int[valid])
  ami_gen_valid <- AMI(c_int[valid], g_int[valid])

  ami_ord_all <- AMI(c_int, o_int)
  ami_fam_all <- AMI(c_int, f_int)
  ami_gen_all <- AMI(c_int, g_int)

  sil_mean <- NA_real_
  if (!is.null(x_vec) && !is.null(y_vec) && n_clusters >= 2) {
    # Compute 2D UMAP silhouette on clustered points
    dmat <- dist(cbind(x_vec[valid], y_vec[valid]))
    sil <- silhouette(as.integer(factor(cluster_vec[valid])), dmat)
    sil_mean <- mean(sil[, "sil_width"])
  }

  tibble(
    layer = layer_name,
    n_species = n_total,
    n_clustered = n_clustered,
    pct_clustered = round(100 * n_clustered / n_total, 2),
    n_clusters = n_clusters,
    ami_order_non_noise = round(ami_ord_valid, 4),
    ami_family_non_noise = round(ami_fam_valid, 4),
    ami_genus_non_noise = round(ami_gen_valid, 4),
    ami_order_all = round(ami_ord_all, 4),
    ami_family_all = round(ami_fam_all, 4),
    ami_genus_all = round(ami_gen_all, 4),
    silhouette_2d_non_noise = round(sil_mean, 4)
  )
}

df_s <- m_songs |> left_join(master |> select(species_idx, order_name, family_sci, genus), by = "species_idx")
df_c <- m_calls |> left_join(master |> select(species_idx, order_name, family_sci, genus), by = "species_idx")

hdbscan_tbl <- bind_rows(
  compute_hdbscan_metrics(df$hdbscan_cluster, df$order_name, df$family_sci, df$genus, "All", df$umap_x, df$umap_y),
  compute_hdbscan_metrics(df_s$hdbscan_cluster_song, df_s$order_name, df_s$family_sci, df_s$genus, "Songs"),
  compute_hdbscan_metrics(df_c$hdbscan_cluster_call, df_c$order_name, df_c$family_sci, df_c$genus, "Calls")
)

rq6_summary <- umap_fid |> left_join(hdbscan_tbl, by = c("layer", "n_species"))
write_csv(rq6_summary, "analysis/tables/session2_rq6_projection_fidelity.csv")
cat("\n--- RQ6: UMAP Projection Fidelity & HDBSCAN Alignment ---\n")
print(rq6_summary, width = 140)

# ==============================================================================
# PART 2: RQ2 — Data Scarcity vs. True Sister-Species Divergence
# ==============================================================================
n_singleton_genera <- sum(df$genus_size_atlas == 1)
n_multisp_genera <- sum(df$genus_size_atlas >= 2)
n_complete_genera <- sum(df$genus_complete_cladetree)

decomp_tbl <- tibble(
  subset = c(
    "All Atlas species (n=8,812)",
    "Singleton-in-Atlas genera (genus_size_atlas = 1; impossible)",
    "Multi-species genera in Atlas (genus_size_atlas >= 2)",
    "100%-complete multi-species genera (Clements 2025)",
    "100%-complete genera with >= 5 Xeno-Canto clips",
    "100%-complete genera with >= 5 clips & 100% solo"
  ),
  n_species = c(
    nrow(df),
    n_singleton_genera,
    n_multisp_genera,
    n_complete_genera,
    sum(df$genus_complete_cladetree & df$n_clips_total >= 5),
    sum(df$genus_complete_cladetree & df$n_clips_total >= 5 & !is.na(df$solo_frac_total) & df$solo_frac_total == 1)
  ),
  same_genus_p1 = c(
    mean(df$nn1_same_genus),
    mean(df$nn1_same_genus[df$genus_size_atlas == 1]),
    mean(df$nn1_same_genus[df$genus_size_atlas >= 2]),
    mean(df$nn1_same_genus[df$genus_complete_cladetree]),
    mean(df$nn1_same_genus[df$genus_complete_cladetree & df$n_clips_total >= 5]),
    mean(df$nn1_same_genus[df$genus_complete_cladetree & df$n_clips_total >= 5 & !is.na(df$solo_frac_total) & df$solo_frac_total == 1])
  ),
  non_genus_gap = 1 - same_genus_p1,
  same_family_p1 = c(
    mean(df$nn1_same_family),
    mean(df$nn1_same_family[df$genus_size_atlas == 1]),
    mean(df$nn1_same_family[df$genus_size_atlas >= 2]),
    mean(df$nn1_same_family[df$genus_complete_cladetree]),
    mean(df$nn1_same_family[df$genus_complete_cladetree & df$n_clips_total >= 5]),
    mean(df$nn1_same_family[df$genus_complete_cladetree & df$n_clips_total >= 5 & !is.na(df$solo_frac_total) & df$solo_frac_total == 1])
  )
) |>
  mutate(across(c(same_genus_p1, non_genus_gap, same_family_p1), ~ round(100 * .x, 2)))

write_csv(decomp_tbl, "analysis/tables/session2_rq2_gap_decomposition.csv")
cat("\n--- RQ2: Non-Genus Gap Decomposition ---\n")
print(decomp_tbl, width = 140)

# Clip-count stratification (1, 2, 3, 4, 5, 6+ clips)
df_clips <- df |>
  filter(n_clips_total >= 1) |>
  mutate(clip_bin = factor(ifelse(n_clips_total >= 6, "6+", as.character(n_clips_total)),
                           levels = c("1", "2", "3", "4", "5", "6+")))

summarize_clip_bins <- function(data_sub, label) {
  data_sub |>
    group_by(clip_bin) |>
    summarise(
      cohort = label,
      n = n(),
      genus_p1 = mean(nn1_same_genus),
      genus_se = sqrt(genus_p1 * (1 - genus_p1) / n),
      family_p1 = mean(nn1_same_family),
      family_se = sqrt(family_p1 * (1 - family_p1) / n),
      .groups = "drop"
    )
}

clip_strat <- bind_rows(
  summarize_clip_bins(df_clips |> filter(genus_size_atlas >= 2), "All multi-species genera"),
  summarize_clip_bins(df_clips |> filter(genus_complete_cladetree), "100%-complete genera (Clements 2025)")
)
write_csv(clip_strat, "analysis/tables/session2_rq2_clip_stratification.csv")
cat("\n--- RQ2: Accuracy vs. Clip Count ---\n")
print(clip_strat, n = 20, width = 120)

# Logistic regression: What predicts same-genus top-1 match among multi-species genera?
df_reg <- df |>
  filter(genus_size_atlas >= 2, n_clips_total >= 1, !is.na(mean_target_logit), !is.na(solo_frac_total)) |>
  mutate(
    log_genus_size = log(genus_size_atlas),
    z_clips = as.numeric(scale(n_clips_total)),
    z_logit = as.numeric(scale(mean_target_logit)),
    z_solo = as.numeric(scale(solo_frac_total)),
    complete_gen = as.integer(genus_complete_cladetree)
  )

glm_gen <- glm(nn1_same_genus ~ z_clips + z_logit + log_genus_size + complete_gen + z_solo,
               data = df_reg, family = binomial())
glm_fam <- glm(nn1_same_family ~ z_clips + z_logit + log(family_size_atlas) + z_solo,
               data = df_reg, family = binomial())

coef_gen <- as.data.frame(summary(glm_gen)$coefficients) |>
  tibble::rownames_to_column("term") |>
  mutate(model = "Same-Genus P@1", odds_ratio = exp(Estimate))
coef_fam <- as.data.frame(summary(glm_fam)$coefficients) |>
  tibble::rownames_to_column("term") |>
  mutate(model = "Same-Family P@1", odds_ratio = exp(Estimate))

reg_tbl <- bind_rows(coef_gen, coef_fam) |>
  rename(estimate = Estimate, std_error = `Std. Error`, z_value = `z value`, p_value = `Pr(>|z|)`)
write_csv(reg_tbl, "analysis/tables/session2_logistic_regression.csv")
cat("\n--- Logistic Regression (Standardized Predictors of P@1) ---\n")
print(reg_tbl, width = 130)

# ==============================================================================
# PART 3: Perch 2.0 Pretraining Confound & Recording-Site Leakage Audit
# ==============================================================================
# 3A: Target logit deciles vs accuracy (among multi-species genera)
logit_deciles <- df_reg |>
  mutate(logit_decile = ntile(mean_target_logit, 10)) |>
  group_by(logit_decile) |>
  summarise(
    n = n(),
    mean_logit = mean(mean_target_logit),
    mean_clips = mean(n_clips_total),
    genus_p1 = mean(nn1_same_genus),
    genus_se = sqrt(genus_p1 * (1 - genus_p1) / n),
    family_p1 = mean(nn1_same_family),
    family_se = sqrt(family_p1 * (1 - family_p1) / n),
    .groups = "drop"
  )
write_csv(logit_deciles, "analysis/tables/session2_perch_logit_deciles.csv")

# 3B: Country & Recordist Leakage in Cross-Family Lookalikes (xfam1)
# Compute chance baseline: sum(p_i^2) across valid non-empty countries / recordists
cnt_freqs <- df |> filter(atlas_country != "") |> count(atlas_country) |> mutate(p = n / sum(n))
chance_same_country <- sum(cnt_freqs$p^2)

rec_freqs <- df |> filter(medoid_recordist != "") |> count(medoid_recordist) |> mutate(p = n / sum(n))
chance_same_recordist <- sum(rec_freqs$p^2)

df_cnt <- df |> filter(xfam1_both_have_country == 1)
df_rec <- df |> filter(xfam1_both_have_recordist == 1)

df_cnt_solo <- df_cnt |> filter(!is.na(solo_frac_total), solo_frac_total == 1)
df_cnt_chorus <- df_cnt |> filter(!is.na(solo_frac_total), solo_frac_total < 1)

# Fisher / proportion test: solo vs non-solo same-country rate in xfam1
cnt_test <- prop.test(
  c(sum(df_cnt_solo$xfam1_same_country), sum(df_cnt_chorus$xfam1_same_country)),
  c(nrow(df_cnt_solo), nrow(df_cnt_chorus))
)

leakage_tbl <- tibble(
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
    sum(df$nn1_both_have_country == 1),
    sum(df$nn1_both_have_recordist == 1)
  ),
  observed_pct = round(100 * c(
    mean(df_cnt$xfam1_same_country),
    mean(df_cnt_solo$xfam1_same_country),
    mean(df_cnt_chorus$xfam1_same_country),
    mean(df_rec$xfam1_same_recordist),
    mean(df$nn1_same_country[df$nn1_both_have_country == 1]),
    mean(df$nn1_same_recordist[df$nn1_both_have_recordist == 1])
  ), 3),
  chance_baseline_pct = round(100 * c(
    chance_same_country,
    chance_same_country,
    chance_same_country,
    chance_same_recordist,
    chance_same_country,
    chance_same_recordist
  ), 3),
  enrichment_ratio = round(observed_pct / chance_baseline_pct, 2)
)
write_csv(leakage_tbl, "analysis/tables/session2_recording_leakage.csv")
cat("\n--- Perch / Recording-Site Leakage Audit ---\n")
print(leakage_tbl, width = 130)
cat(sprintf("Solo vs. Non-Solo cross-family same-country prop.test p = %.4g\n", cnt_test$p.value))

# ==============================================================================
# PART 4: Publication-Quality ggplot2 Figures
# ==============================================================================
# Figure 2A: Clip Count vs. Same-Genus / Same-Family P@1
plot_clip_long <- clip_strat |>
  pivot_longer(cols = c(genus_p1, family_p1), names_to = "level", values_to = "acc") |>
  mutate(
    se = ifelse(level == "genus_p1", genus_se, family_se),
    level = ifelse(level == "genus_p1", "Same-Genus P@1", "Same-Family P@1")
  )

p_clip <- ggplot(plot_clip_long, aes(x = clip_bin, y = acc, color = cohort, group = cohort)) +
  geom_ribbon(aes(ymin = pmax(0, acc - 1.96 * se), ymax = pmin(1, acc + 1.96 * se), fill = cohort),
              alpha = 0.14, color = NA) +
  geom_line(linewidth = 1.0) +
  geom_point(size = 2.6) +
  facet_wrap(~ level, ncol = 2) +
  scale_y_continuous(labels = percent_format(accuracy = 1)) +
  coord_cartesian(ylim = c(0.10, 0.82)) +
  scale_color_manual(values = c("All multi-species genera" = "#1f78b4",
                                "100%-complete genera (Clements 2025)" = "#d95f02")) +
  scale_fill_manual(values = c("All multi-species genera" = "#1f78b4",
                               "100%-complete genera (Clements 2025)" = "#d95f02")) +
  labs(
    title = "Separating Recording Scarcity from True Sister-Species Divergence (RQ2)",
    subtitle = "Top-1 k-NN accuracy in 1,536-D Perch 2.0 space vs. Xeno-Canto clips per species (shaded = 95% CI)",
    x = "Number of Xeno-Canto clips per species (post-outlier trimming)",
    y = "Top-1 Nearest-Neighbor Accuracy",
    color = NULL, fill = NULL,
    caption = "Source: Atlas of Birdsong v4 (8,812 species) joined with CladeTree (McTavish et al. 2025). Monotypic/singleton genera excluded."
  ) +
  theme_atlas() +
  theme(legend.position = "top")

ggsave("analysis/figures/fig02_clip_count_vs_accuracy.png", p_clip, width = 9.5, height = 4.6, dpi = 300)
ggsave("analysis/figures/fig02_clip_count_vs_accuracy.svg", p_clip, width = 9.5, height = 4.6, device = grDevices::svg)

# Figure 2B: Perch Target Logit Confound & Recording-Site Leakage
p_logit <- ggplot(logit_deciles, aes(x = mean_logit)) +
  geom_line(aes(y = family_p1, color = "Same-Family P@1"), linewidth = 1.0) +
  geom_point(aes(y = family_p1, color = "Same-Family P@1"), size = 2.4) +
  geom_line(aes(y = genus_p1, color = "Same-Genus P@1"), linewidth = 1.0) +
  geom_point(aes(y = genus_p1, color = "Same-Genus P@1"), size = 2.4) +
  scale_y_continuous(labels = percent_format(accuracy = 1), limits = c(0.15, 0.90)) +
  scale_color_manual(values = c("Same-Family P@1" = "#1b9e77", "Same-Genus P@1" = "#7570b3")) +
  labs(
    title = "A. Perch Classifier Confidence Confound",
    subtitle = "Deciles of mean target logit (multi-species genera)",
    x = "Mean Perch 2.0 Target Logit",
    y = "Top-1 Accuracy",
    color = NULL
  ) +
  theme_atlas() +
  theme(legend.position = "bottom")

leak_plot_df <- leakage_tbl |>
  filter(grepl("Cross-family", metric)) |>
  mutate(short_label = c("Same Country\n(All)", "Same Country\n(100% Solo)",
                         "Same Country\n(<100% Solo)", "Same Recordist\n(All)"))

p_leak <- ggplot(leak_plot_df, aes(x = factor(short_label, levels = short_label), y = enrichment_ratio)) +
  geom_col(fill = "#e7298a", alpha = 0.85, width = 0.6) +
  geom_hline(yintercept = 1, linetype = "dashed", color = "#333333") +
  geom_text(aes(label = sprintf("%.2fx\n(%.1f%%)", enrichment_ratio, observed_pct)),
            vjust = -0.35, size = 3.1, fontface = "bold") +
  scale_y_continuous(expand = expansion(mult = c(0, 0.22))) +
  labs(
    title = "B. Cross-Family Lookalike Leakage",
    subtitle = "Enrichment over random baseline (dashed = 1.0x)",
    x = NULL,
    y = "Observed / Random Baseline"
  ) +
  theme_atlas()

p_confound <- p_logit + p_leak +
  plot_annotation(
    title = "Perch 2.0 Pretraining & Recording-Site Confound Audit",
    caption = "Source: Atlas of Birdsong v4 clip metadata (v4_clips.parquet). Perch 2.0 (van Merriënboer et al. 2025)."
  )

ggsave("analysis/figures/fig02_perch_confound_audit.png", p_confound, width = 10.5, height = 4.8, dpi = 300)
ggsave("analysis/figures/fig02_perch_confound_audit.svg", p_confound, width = 10.5, height = 4.8, device = grDevices::svg)

cat("\nSaved Session 2 tables and figures cleanly.\n")
