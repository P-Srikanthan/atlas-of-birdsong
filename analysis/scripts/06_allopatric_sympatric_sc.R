# Session 6 (R): Separate Songs-Only (n=7,449) vs. Calls-Only (n=7,835)
# Allopatric (>3,000 km) vs. Regional vs. Sympatric (<1,000 km) Cross-Family Convergence (RQ5).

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
cat("=== Session 6 (Songs vs. Calls Separate): Allopatric vs. Sympatric Stratification ===\n")

master  <- read_parquet("analysis/cache/master_species.parquet") |> as_tibble()
m_songs <- read_parquet("analysis/cache/session2_songs_metrics.parquet") |> as_tibble()
m_calls <- read_parquet("analysis/cache/session2_calls_metrics.parquet") |> as_tibble()

haversine_vec <- function(lat1, lon1, lat2, lon2) {
  rad <- pi / 180
  dlat <- (lat2 - lat1) * rad
  dlon <- (lon2 - lon1) * rad
  a <- sin(dlat / 2)^2 + cos(lat1 * rad) * cos(lat2 * rad) * sin(dlon / 2)^2
  a <- pmin(pmax(a, 0), 1)
  2 * 6371.0088 * asin(sqrt(a))
}

analyze_layer_geo <- function(m_layer, layer_label) {
  sp_vec <- m_layer$species_idx
  xfam1_sp <- sp_vec[m_layer$xfam1_neighbor_local_idx + 1L]
  solo_col <- if (layer_label == "Songs") "solo_frac_song" else "solo_frac_call"

  df_x <- m_layer |>
    transmute(
      species_idx,
      xfam1_species_idx = xfam1_sp,
      xfam1_sim_layer = xfam1_sim
    ) |>
    left_join(master, by = "species_idx") |>
    mutate(solo_self = .data[[solo_col]]) |>
    left_join(
      master |> select(
        nb_idx = species_idx, nb_name = common_name, nb_sci = scientific_name,
        nb_fam = family_sci, nb_ord = order_name, nb_lat = geo_lat, nb_lon = geo_lon,
        nb_mass = Mass, nb_hab = Habitat_Density, nb_life = Primary_Lifestyle,
        nb_solo = all_of(solo_col), nb_aud = aud_url, nb_cnt = atlas_country
      ),
      by = c("xfam1_species_idx" = "nb_idx")
    )

  # Sanity check: all cross-family neighbors must differ in family_sci
  stopifnot(all(df_x$family_sci != df_x$nb_fam))

  df_x <- df_x |>
    mutate(
      layer = layer_label,
      geo_dist_km = ifelse(!is.na(geo_lat) & !is.na(nb_lat),
                           haversine_vec(geo_lat, geo_lon, nb_lat, nb_lon), NA_real_),
      geo_regime = case_when(
        is.na(geo_dist_km) ~ NA_character_,
        geo_dist_km < 1000 ~ "Sympatric (<1,000 km)",
        geo_dist_km <= 3000 ~ "Regional (1,000-3,000 km)",
        TRUE ~ "Allopatric (>3,000 km)"
      ),
      geo_regime = factor(geo_regime, levels = c("Sympatric (<1,000 km)", "Regional (1,000-3,000 km)", "Allopatric (>3,000 km)")),
      both_solo = !is.na(solo_self) & !is.na(nb_solo) & solo_self == 1 & nb_solo == 1,
      abs_log_mass_diff = ifelse(!is.na(Mass) & !is.na(nb_mass) & Mass > 0 & nb_mass > 0,
                                 abs(log10(Mass) - log10(nb_mass)), NA_real_),
      same_hab  = !is.na(Habitat_Density) & !is.na(nb_hab) & Habitat_Density == nb_hab,
      same_life = !is.na(Primary_Lifestyle) & !is.na(nb_life) & Primary_Lifestyle == nb_life,
      cross_order = order_name != nb_ord
    )

  sym_sims <- df_x$xfam1_sim_layer[df_x$geo_regime == "Sympatric (<1,000 km)" & !is.na(df_x$geo_regime)]
  all_sims <- df_x$xfam1_sim_layer[df_x$geo_regime == "Allopatric (>3,000 km)" & !is.na(df_x$geo_regime)]
  wt <- wilcox.test(sym_sims, all_sims)

  sym_df <- df_x |> filter(geo_regime == "Sympatric (<1,000 km)", !is.na(solo_self), !is.na(nb_solo))
  wt_solo <- wilcox.test(xfam1_sim_layer ~ both_solo, data = sym_df)

  cat(sprintf("[%s] Sympatric vs Allopatric median cosine: %.4f vs %.4f (diff=+%.4f, Wilcoxon p=%.4g)\n",
              layer_label, median(sym_sims), median(all_sims), median(sym_sims) - median(all_sims), wt$p.value))
  cat(sprintf("[%s] Within Sympatric: both_solo TRUE=%.4f (n=%d) vs FALSE=%.4f (n=%d), Wilcoxon p=%.4g\n",
              layer_label,
              median(sym_df$xfam1_sim_layer[sym_df$both_solo]), sum(sym_df$both_solo),
              median(sym_df$xfam1_sim_layer[!sym_df$both_solo]), sum(!sym_df$both_solo), wt_solo$p.value))

  n_geo_valid <- sum(!is.na(df_x$geo_regime))
  geo_summ <- df_x |>
    filter(!is.na(geo_regime)) |>
    group_by(geo_regime) |>
    summarise(
      layer = layer_label,
      n_species = n(),
      pct_of_xfam = round(100 * n() / n_geo_valid, 2),
      mean_xfam_sim = round(mean(xfam1_sim_layer), 4),
      median_xfam_sim = round(median(xfam1_sim_layer), 4),
      pct_cross_order = round(100 * mean(cross_order), 2),
      pct_both_solo = round(100 * mean(both_solo, na.rm = TRUE), 2),
      mean_abs_log_mass_diff = round(mean(abs_log_mass_diff, na.rm = TRUE), 3),
      pct_same_hab = round(100 * mean(same_hab, na.rm = TRUE), 2),
      pct_same_life = round(100 * mean(same_life, na.rm = TRUE), 2),
      wilcox_sym_vs_allo_p = wt$p.value,
      wilcox_sym_solo_p = wt_solo$p.value,
      .groups = "drop"
    ) |>
    relocate(layer, geo_regime)

  top25 <- df_x |>
    filter(geo_regime == "Allopatric (>3,000 km)", cross_order, both_solo) |>
    mutate(pair_key = paste(pmin(species_idx, xfam1_species_idx), pmax(species_idx, xfam1_species_idx), sep = "_")) |>
    arrange(desc(xfam1_sim_layer)) |>
    distinct(pair_key, .keep_all = TRUE) |>
    transmute(
      layer = layer_label,
      rank = row_number(),
      species_a = common_name, sci_a = scientific_name, fam_a = family_sci, ord_a = order_name,
      species_b = nb_name, sci_b = nb_sci, fam_b = nb_fam, ord_b = nb_ord,
      perch_cosine = round(xfam1_sim_layer, 4),
      geo_dist_km = round(geo_dist_km, 1),
      mass_a = Mass, mass_b = nb_mass,
      hab_a = Habitat_Density, hab_b = nb_hab
    ) |>
    slice_head(n = 25)

  list(df = df_x, summary = geo_summ, top25 = top25, wt_p = wt$p.value,
       med_sym = median(sym_sims), med_all = median(all_sims))
}

res_s <- analyze_layer_geo(m_songs, "Songs")
res_c <- analyze_layer_geo(m_calls, "Calls")

summary_sc <- bind_rows(res_s$summary, res_c$summary)
top25_sc   <- bind_rows(res_s$top25, res_c$top25)

write_csv(summary_sc, "analysis/tables/session6_allopatric_vs_sympatric_summary_sc.csv")
write_csv(top25_sc,   "analysis/tables/session6_top25_allopatric_cross_order_sc.csv")

cat("\n--- Allopatric vs. Sympatric Summary (Songs vs. Calls) ---\n")
print(summary_sc, width = 150)

cat("\n--- Top 5 Verified Allopatric Cross-Order Lookalikes (Songs) ---\n")
print(res_s$top25 |> slice_head(n = 5) |> select(rank, species_a, ord_a, species_b, ord_b, perch_cosine, geo_dist_km), width = 140)
cat("\n--- Top 5 Verified Allopatric Cross-Order Lookalikes (Calls) ---\n")
print(res_c$top25 |> slice_head(n = 5) |> select(rank, species_a, ord_a, species_b, ord_b, perch_cosine, geo_dist_km), width = 140)

# Figure 6_sc: Faceted Violin + Boxplot for Songs vs. Calls
plot_df <- bind_rows(
  res_s$df |> select(layer, geo_regime, xfam1_sim_layer),
  res_c$df |> select(layer, geo_regime, xfam1_sim_layer)
) |>
  filter(!is.na(geo_regime)) |>
  mutate(
    layer_facet = factor(
      ifelse(
        layer == "Songs",
        sprintf("Songs-Only (n=%d geo-matched)\nSym %.3f vs. Allo %.3f (p=%.2g)",
                sum(!is.na(res_s$df$geo_regime)), res_s$med_sym, res_s$med_all, res_s$wt_p),
        sprintf("Calls-Only (n=%d geo-matched)\nSym %.3f vs. Allo %.3f (p=%.2g)",
                sum(!is.na(res_c$df$geo_regime)), res_c$med_sym, res_c$med_all, res_c$wt_p)
      ),
      levels = c(
        sprintf("Songs-Only (n=%d geo-matched)\nSym %.3f vs. Allo %.3f (p=%.2g)",
                sum(!is.na(res_s$df$geo_regime)), res_s$med_sym, res_s$med_all, res_s$wt_p),
        sprintf("Calls-Only (n=%d geo-matched)\nSym %.3f vs. Allo %.3f (p=%.2g)",
                sum(!is.na(res_c$df$geo_regime)), res_c$med_sym, res_c$med_all, res_c$wt_p)
      )
    )
  )

p6_sc <- ggplot(plot_df, aes(x = geo_regime, y = xfam1_sim_layer, fill = geo_regime)) +
  geom_violin(alpha = 0.72, trim = TRUE) +
  geom_boxplot(width = 0.18, fill = "white", outlier.alpha = 0.12, outlier.size = 0.65) +
  facet_wrap(~ layer_facet, ncol = 2) +
  scale_fill_manual(values = c(
    "Sympatric (<1,000 km)"     = "#e7298a",
    "Regional (1,000-3,000 km)" = "#d95f02",
    "Allopatric (>3,000 km)"    = "#1b9e77"
  ), guide = "none") +
  labs(
    title = "Allopatric vs. Sympatric Cross-Family Acoustic Lookalikes: Songs-Only vs. Calls-Only (RQ5)",
    subtitle = "Strictly separated 1,536-D Perch 2.0 cosine similarity to nearest cross-family neighbor",
    x = "Geographic Separation Between Cross-Family Top-1 Lookalikes",
    y = "Perch 2.0 1,536-D Cosine Similarity",
    caption = "Allopatric (>3,000 km) pairs occur on separate continents/realms—ruling out shared local background-chorus bleed."
  ) +
  theme_atlas() +
  theme(axis.text.x = element_text(angle = 12, hjust = 1))

ggsave("analysis/figures/fig06_allopatric_vs_sympatric_sc.svg", p6_sc, width = 11.4, height = 5.2, device = grDevices::svg)

cat("\nSession 6 (Songs vs. Calls) complete!\n")
