# Session 6 Part 1 (R): Allopatric vs. Sympatric Cross-Family Convergence Stratification
# & Targeted Pair Selection for Frame-Level Mel-Spectrogram DTW Audit (RQ5)

source("analysis/scripts/_common.R")

suppressPackageStartupMessages({
  library(arrow)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(ggplot2)
  library(scales)
})

set.seed(42)
cat("=== Session 6 Part 1: Allopatric vs. Sympatric Stratification ===\n")

master <- read_parquet("analysis/cache/master_species.parquet") |> as_tibble()
m_all  <- read_parquet("analysis/cache/session2_all_metrics.parquet") |> as_tibble()

haversine_vec <- function(lat1, lon1, lat2, lon2) {
  rad <- pi / 180
  dlat <- (lat2 - lat1) * rad
  dlon <- (lon2 - lon1) * rad
  a <- sin(dlat / 2)^2 + cos(lat1 * rad) * cos(lat2 * rad) * sin(dlon / 2)^2
  a <- pmin(pmax(a, 0), 1)
  2 * 6371.0088 * asin(sqrt(a))
}

# Build full cross-family lookalike table
df_x <- master |>
  left_join(m_all |> select(species_idx, xfam1_nb = xfam1_neighbor_local_idx, xfam1_sim_ex = xfam1_sim,
                            nn1_nb = nn1_neighbor_local_idx, nn1_sim_ex = nn1_sim, nn1_same_genus),
            by = "species_idx") |>
  left_join(
    master |> select(
      nb_idx = species_idx, nb_name = common_name, nb_sci = scientific_name,
      nb_fam = family_sci, nb_ord = order_name, nb_lat = geo_lat, nb_lon = geo_lon,
      nb_mass = Mass, nb_hab = Habitat_Density, nb_life = Primary_Lifestyle,
      nb_solo = solo_frac_total, nb_aud = aud_url, nb_start = aud_start, nb_cnt = atlas_country
    ),
    by = c("xfam1_nb" = "nb_idx")
  ) |>
  mutate(
    geo_dist_km = ifelse(!is.na(geo_lat) & !is.na(nb_lat),
                         haversine_vec(geo_lat, geo_lon, nb_lat, nb_lon), NA_real_),
    geo_regime = case_when(
      is.na(geo_dist_km) ~ NA_character_,
      geo_dist_km < 1000 ~ "Sympatric (<1,000 km)",
      geo_dist_km <= 3000 ~ "Regional (1,000-3,000 km)",
      TRUE ~ "Allopatric (>3,000 km)"
    ),
    geo_regime = factor(geo_regime, levels = c("Sympatric (<1,000 km)", "Regional (1,000-3,000 km)", "Allopatric (>3,000 km)")),
    both_solo = !is.na(solo_frac_total) & !is.na(nb_solo) & solo_frac_total == 1 & nb_solo == 1,
    abs_log_mass_diff = ifelse(!is.na(Mass) & !is.na(nb_mass) & Mass > 0 & nb_mass > 0,
                               abs(log10(Mass) - log10(nb_mass)), NA_real_),
    same_hab = !is.na(Habitat_Density) & !is.na(nb_hab) & Habitat_Density == nb_hab,
    same_life = !is.na(Primary_Lifestyle) & !is.na(nb_life) & Primary_Lifestyle == nb_life,
    cross_order = order_name != nb_ord
  )

# Summary across geographic regimes
geo_summary <- df_x |>
  filter(!is.na(geo_regime)) |>
  group_by(geo_regime) |>
  summarise(
    n_species = n(),
    pct_of_xfam = round(100 * n() / sum(!is.na(df_x$geo_regime)), 2),
    mean_xfam_sim = round(mean(xfam1_sim_ex), 4),
    median_xfam_sim = round(median(xfam1_sim_ex), 4),
    pct_cross_order = round(100 * mean(cross_order), 2),
    pct_both_solo = round(100 * mean(both_solo, na.rm = TRUE), 2),
    mean_abs_log_mass_diff = round(mean(abs_log_mass_diff, na.rm = TRUE), 3),
    pct_same_hab = round(100 * mean(same_hab, na.rm = TRUE), 2),
    pct_same_life = round(100 * mean(same_life, na.rm = TRUE), 2),
    .groups = "drop"
  )

write_csv(geo_summary, "analysis/tables/session6_allopatric_vs_sympatric_summary.csv")
cat("\n--- Allopatric vs. Sympatric Cross-Family Lookalikes (All 8,812 species) ---\n")
print(geo_summary, width = 150)

# Statistical test: Is Sympatric xfam1_sim higher than Allopatric xfam1_sim?
sym_sims <- df_x$xfam1_sim_ex[df_x$geo_regime == "Sympatric (<1,000 km)" & !is.na(df_x$geo_regime)]
all_sims <- df_x$xfam1_sim_ex[df_x$geo_regime == "Allopatric (>3,000 km)" & !is.na(df_x$geo_regime)]
wt <- wilcox.test(sym_sims, all_sims)
cat(sprintf("Wilcoxon test Sympatric vs Allopatric xfam1_sim: median %.4f vs %.4f, p = %.4g\n",
            median(sym_sims), median(all_sims), wt$p.value))

# Also check: Within Sympatric (<1,000 km), does both_solo reduce xfam1_sim?
sym_df <- df_x |> filter(geo_regime == "Sympatric (<1,000 km)", !is.na(solo_frac_total), !is.na(nb_solo))
wt_solo <- wilcox.test(xfam1_sim_ex ~ both_solo, data = sym_df)
cat(sprintf("Within Sympatric (<1,000 km): both_solo=TRUE median=%.4f (n=%d) vs FALSE median=%.4f (n=%d), p=%.4g\n",
            median(sym_df$xfam1_sim_ex[sym_df$both_solo]), sum(sym_df$both_solo),
            median(sym_df$xfam1_sim_ex[!sym_df$both_solo]), sum(!sym_df$both_solo), wt_solo$p.value))

# Save Top 25 Verified Allopatric Cross-Order Lookalikes (both_solo == TRUE, >3,000 km apart!)
top_allopatric <- df_x |>
  filter(geo_regime == "Allopatric (>3,000 km)", cross_order, both_solo,
         aud_url != "", nb_aud != "") |>
  mutate(pair_key = paste(pmin(species_idx, xfam1_nb), pmax(species_idx, xfam1_nb), sep = "_")) |>
  arrange(desc(xfam1_sim_ex)) |>
  distinct(pair_key, .keep_all = TRUE) |>
  select(
    species_a = common_name, sci_a = scientific_name, fam_a = family_sci, ord_a = order_name,
    species_b = nb_name, sci_b = nb_sci, fam_b = nb_fam, ord_b = nb_ord,
    perch_cosine = xfam1_sim_ex, geo_dist_km, mass_a = Mass, mass_b = nb_mass,
    hab_a = Habitat_Density, hab_b = nb_hab
  ) |>
  slice_head(n = 25)
write_csv(top_allopatric, "analysis/tables/session6_top25_allopatric_cross_order.csv")
cat("\n--- Top 10 Verified Allopatric Cross-Order Lookalikes (>3,000 km, 100% Solo) ---\n")
print(top_allopatric |> slice_head(n = 10) |> select(species_a, ord_a, species_b, ord_b, perch_cosine, geo_dist_km), width = 140)

# ==============================================================================
# Select 200 Targeted Pairs for Mel-Spectrogram DTW Audit:
#   - 50 top deduplicated Allopatric Cross-Family pairs (>3,000 km, valid audio)
#   - 50 top deduplicated Sympatric Cross-Family pairs (<1,000 km, valid audio)
#   - 100 deduplicated Sister-Species (Same-Genus top-1) pairs (valid audio)
# ==============================================================================
valid_xfam <- df_x |>
  filter(!is.na(geo_regime), aud_url != "", nb_aud != "",
         grepl("xeno-canto.org", aud_url), grepl("xeno-canto.org", nb_aud)) |>
  mutate(pair_key = paste(pmin(species_idx, xfam1_nb), pmax(species_idx, xfam1_nb), sep = "_")) |>
  arrange(desc(xfam1_sim_ex)) |>
  distinct(pair_key, .keep_all = TRUE)

pairs_allo <- valid_xfam |>
  filter(geo_regime == "Allopatric (>3,000 km)") |>
  slice_head(n = 50) |>
  transmute(
    pair_type = "Allopatric Cross-Family",
    idx_a = species_idx, idx_b = xfam1_nb,
    name_a = common_name, name_b = nb_name,
    fam_a = family_sci, fam_b = nb_fam,
    ord_a = order_name, ord_b = nb_ord,
    perch_cosine = xfam1_sim_ex, geo_dist_km = round(geo_dist_km, 1),
    both_solo = both_solo,
    aud_a = aud_url, start_a = aud_start,
    aud_b = nb_aud, start_b = nb_start
  )

pairs_symp <- valid_xfam |>
  filter(geo_regime == "Sympatric (<1,000 km)") |>
  slice_head(n = 50) |>
  transmute(
    pair_type = "Sympatric Cross-Family",
    idx_a = species_idx, idx_b = xfam1_nb,
    name_a = common_name, name_b = nb_name,
    fam_a = family_sci, fam_b = nb_fam,
    ord_a = order_name, ord_b = nb_ord,
    perch_cosine = xfam1_sim_ex, geo_dist_km = round(geo_dist_km, 1),
    both_solo = both_solo,
    aud_a = aud_url, start_a = aud_start,
    aud_b = nb_aud, start_b = nb_start
  )

# Sister-species (Same-Genus top-1) pairs
df_sis <- master |>
  left_join(m_all |> select(species_idx, nn1_nb = nn1_neighbor_local_idx, nn1_sim_ex = nn1_sim, nn1_same_genus),
            by = "species_idx") |>
  filter(nn1_same_genus == 1, aud_url != "", grepl("xeno-canto.org", aud_url)) |>
  left_join(
    master |> select(
      nb_idx = species_idx, nb_name = common_name, nb_fam = family_sci, nb_ord = order_name,
      nb_lat = geo_lat, nb_lon = geo_lon, nb_solo = solo_frac_total, nb_aud = aud_url, nb_start = aud_start
    ),
    by = c("nn1_nb" = "nb_idx")
  ) |>
  filter(!is.na(nb_aud), grepl("xeno-canto.org", nb_aud)) |>
  mutate(
    pair_key = paste(pmin(species_idx, nn1_nb), pmax(species_idx, nn1_nb), sep = "_"),
    geo_dist_km = ifelse(!is.na(geo_lat) & !is.na(nb_lat), haversine_vec(geo_lat, geo_lon, nb_lat, nb_lon), NA_real_),
    both_solo = !is.na(solo_frac_total) & !is.na(nb_solo) & solo_frac_total == 1 & nb_solo == 1
  ) |>
  distinct(pair_key, .keep_all = TRUE)

# Stratified sample of 100 sister-species pairs across similarity range (top 50 + random 50)
pairs_sis <- bind_rows(
  df_sis |> arrange(desc(nn1_sim_ex)) |> slice_head(n = 50),
  df_sis |> arrange(desc(nn1_sim_ex)) |> slice(-(1:50)) |> slice_sample(n = 50)
) |>
  transmute(
    pair_type = "Sister-Species (Same-Genus)",
    idx_a = species_idx, idx_b = nn1_nb,
    name_a = common_name, name_b = nb_name,
    fam_a = family_sci, fam_b = nb_fam,
    ord_a = order_name, ord_b = nb_ord,
    perch_cosine = nn1_sim_ex, geo_dist_km = round(geo_dist_km, 1),
    both_solo = both_solo,
    aud_a = aud_url, start_a = aud_start,
    aud_b = nb_aud, start_b = nb_start
  )

dtw_pairs <- bind_rows(pairs_allo, pairs_symp, pairs_sis)
write_csv(dtw_pairs, "analysis/cache/session6_dtw_pairs.csv")
cat(sprintf("\nSaved %d targeted DTW pairs (%d unique Xeno-Canto clips) to analysis/cache/session6_dtw_pairs.csv\n",
            nrow(dtw_pairs), length(unique(c(dtw_pairs$aud_a, dtw_pairs$aud_b)))))

# Figure 6A: Allopatric vs Sympatric Cross-Family Convergence
p6a <- df_x |>
  filter(!is.na(geo_regime)) |>
  ggplot(aes(x = geo_regime, y = xfam1_sim_ex, fill = geo_regime)) +
  geom_violin(alpha = 0.7, trim = TRUE) +
  geom_boxplot(width = 0.18, fill = "white", outlier.alpha = 0.15, outlier.size = 0.7) +
  scale_fill_manual(values = c("Sympatric (<1,000 km)" = "#e7298a",
                               "Regional (1,000-3,000 km)" = "#d95f02",
                               "Allopatric (>3,000 km)" = "#1b9e77"), guide = "none") +
  labs(
    title = "Allopatric vs. Sympatric Cross-Family Acoustic Lookalikes (RQ5)",
    subtitle = sprintf("All 8,400 geo-matched species | Sympatric vs. Allopatric median: %.3f vs. %.3f (Wilcoxon p = %.2g)",
                       median(sym_sims), median(all_sims), wt$p.value),
    x = "Geographic Separation Between Cross-Family Top-1 Lookalikes",
    y = "Perch 2.0 1,536-D Cosine Similarity",
    caption = "Allopatric (>3,000 km) pairs occur on separate continents/realms—ruling out shared local rainforest background-chorus bleed."
  ) +
  theme_atlas()

ggsave("analysis/figures/fig06_allopatric_vs_sympatric.png", p6a, width = 9.0, height = 5.0, dpi = 300)
ggsave("analysis/figures/fig06_allopatric_vs_sympatric.svg", p6a, width = 9.0, height = 5.0, device = grDevices::svg)
