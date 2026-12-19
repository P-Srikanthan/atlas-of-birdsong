# Session 6 Step 1 (R): Strictly Separated Songs-Only & Calls-Only Pair Selection
# for Frame-Level Mel-Spectrogram DTW Audit (RQ5)

source("analysis/scripts/_common.R")

suppressPackageStartupMessages({
  library(arrow)
  library(dplyr)
  library(tidyr)
  library(readr)
})

set.seed(42)
cat("=== Session 6 Step 1 (_sc): Selecting Songs-Only & Calls-Only DTW Pairs ===\n")

master  <- read_parquet("analysis/cache/master_species.parquet") |> as_tibble()
m_songs <- read_parquet("analysis/cache/session2_songs_metrics.parquet") |> as_tibble()
m_calls <- read_parquet("analysis/cache/session2_calls_metrics.parquet") |> as_tibble()
clips   <- read_parquet(
  "data/v4_clips.parquet",
  col_select = c("species_idx", "xc_id", "vocal_type", "target_logit", "top1_matches", "is_solo")
) |> as_tibble()

haversine_vec <- function(lat1, lon1, lat2, lon2) {
  rad <- pi / 180
  dlat <- (lat2 - lat1) * rad
  dlon <- (lon2 - lon1) * rad
  a <- sin(dlat / 2)^2 + cos(lat1 * rad) * cos(lat2 * rad) * sin(dlon / 2)^2
  a <- pmin(pmax(a, 0), 1)
  2 * 6371.0088 * asin(sqrt(a))
}

select_layer_pairs <- function(m_layer, layer_label) {
  vtype <- if (layer_label == "Songs") "song" else "call"
  solo_col <- if (layer_label == "Songs") "solo_frac_song" else "solo_frac_call"

  # Pick best clip per species for this vocal_type: prefer solo, then highest target_logit
  best_clips <- clips |>
    filter(vocal_type == vtype, !is.na(xc_id), xc_id != "") |>
    arrange(species_idx, desc(is_solo), desc(top1_matches), desc(target_logit)) |>
    group_by(species_idx) |>
    slice_head(n = 1) |>
    ungroup() |>
    select(species_idx, best_xc_id = xc_id, best_logit = target_logit, best_is_solo = is_solo)

  sp_vec <- m_layer$species_idx
  xfam1_sp <- sp_vec[m_layer$xfam1_neighbor_local_idx + 1L]
  nn1_sp   <- sp_vec[m_layer$nn1_neighbor_local_idx + 1L]

  # 1. Cross-family pairs (Allopatric & Sympatric)
  df_x <- m_layer |>
    transmute(
      species_idx,
      xfam1_species_idx = xfam1_sp,
      xfam1_sim_layer = xfam1_sim
    ) |>
    left_join(master |> select(
      species_idx, common_name, family_sci, order_name, geo_lat, geo_lon,
      solo_self = all_of(solo_col), aud_url
    ), by = "species_idx") |>
    left_join(master |> select(
      nb_idx = species_idx, nb_name = common_name, nb_fam = family_sci, nb_ord = order_name,
      nb_lat = geo_lat, nb_lon = geo_lon, nb_solo = all_of(solo_col), nb_aud = aud_url
    ), by = c("xfam1_species_idx" = "nb_idx")) |>
    left_join(best_clips |> rename(xc_a = best_xc_id), by = "species_idx") |>
    left_join(best_clips |> select(species_idx, xc_b = best_xc_id),
              by = c("xfam1_species_idx" = "species_idx")) |>
    filter(!is.na(xc_a), !is.na(xc_b), xc_a != "", xc_b != "")

  stopifnot(all(df_x$family_sci != df_x$nb_fam))

  df_x <- df_x |>
    mutate(
      geo_dist_km = ifelse(!is.na(geo_lat) & !is.na(nb_lat),
                           haversine_vec(geo_lat, geo_lon, nb_lat, nb_lon), NA_real_),
      geo_regime = case_when(
        is.na(geo_dist_km) ~ NA_character_,
        geo_dist_km < 1000 ~ "Sympatric (<1,000 km)",
        geo_dist_km <= 3000 ~ "Regional (1,000-3,000 km)",
        TRUE ~ "Allopatric (>3,000 km)"
      ),
      both_solo = !is.na(solo_self) & !is.na(nb_solo) & solo_self == 1 & nb_solo == 1,
      pair_key = paste(pmin(species_idx, xfam1_species_idx), pmax(species_idx, xfam1_species_idx), sep = "_")
    ) |>
    filter(!is.na(geo_regime)) |>
    arrange(desc(both_solo), desc(xfam1_sim_layer)) |>
    distinct(pair_key, .keep_all = TRUE)

  pairs_allo <- df_x |>
    filter(geo_regime == "Allopatric (>3,000 km)") |>
    arrange(desc(both_solo), desc(xfam1_sim_layer)) |>
    slice_head(n = 50) |>
    transmute(
      layer = layer_label,
      pair_type = "Allopatric Cross-Family",
      idx_a = species_idx, idx_b = xfam1_species_idx,
      name_a = common_name, name_b = nb_name,
      fam_a = family_sci, fam_b = nb_fam,
      ord_a = order_name, ord_b = nb_ord,
      perch_cosine = xfam1_sim_layer,
      geo_dist_km = round(geo_dist_km, 1),
      both_solo = both_solo,
      xc_a = as.character(xc_a), xc_b = as.character(xc_b),
      master_aud_a = aud_url, master_aud_b = nb_aud
    )

  pairs_symp <- df_x |>
    filter(geo_regime == "Sympatric (<1,000 km)") |>
    arrange(desc(both_solo), desc(xfam1_sim_layer)) |>
    slice_head(n = 50) |>
    transmute(
      layer = layer_label,
      pair_type = "Sympatric Cross-Family",
      idx_a = species_idx, idx_b = xfam1_species_idx,
      name_a = common_name, name_b = nb_name,
      fam_a = family_sci, fam_b = nb_fam,
      ord_a = order_name, ord_b = nb_ord,
      perch_cosine = xfam1_sim_layer,
      geo_dist_km = round(geo_dist_km, 1),
      both_solo = both_solo,
      xc_a = as.character(xc_a), xc_b = as.character(xc_b),
      master_aud_a = aud_url, master_aud_b = nb_aud
    )

  # 2. Sister-Species (Same-Genus) top-50 pairs
  df_sis <- m_layer |>
    transmute(
      species_idx,
      nn1_species_idx = nn1_sp,
      nn1_sim_layer = nn1_sim,
      nn1_same_genus
    ) |>
    filter(nn1_same_genus == 1) |>
    left_join(master |> select(
      species_idx, common_name, family_sci, order_name, geo_lat, geo_lon,
      solo_self = all_of(solo_col), aud_url
    ), by = "species_idx") |>
    left_join(master |> select(
      nb_idx = species_idx, nb_name = common_name, nb_fam = family_sci, nb_ord = order_name,
      nb_lat = geo_lat, nb_lon = geo_lon, nb_solo = all_of(solo_col), nb_aud = aud_url
    ), by = c("nn1_species_idx" = "nb_idx")) |>
    left_join(best_clips |> select(species_idx, xc_a = best_xc_id), by = "species_idx") |>
    left_join(best_clips |> select(species_idx, xc_b = best_xc_id),
              by = c("nn1_species_idx" = "species_idx")) |>
    filter(!is.na(xc_a), !is.na(xc_b), xc_a != "", xc_b != "") |>
    mutate(
      geo_dist_km = ifelse(!is.na(geo_lat) & !is.na(nb_lat),
                           haversine_vec(geo_lat, geo_lon, nb_lat, nb_lon), NA_real_),
      both_solo = !is.na(solo_self) & !is.na(nb_solo) & solo_self == 1 & nb_solo == 1,
      pair_key = paste(pmin(species_idx, nn1_species_idx), pmax(species_idx, nn1_species_idx), sep = "_")
    ) |>
    arrange(desc(nn1_sim_layer)) |>
    distinct(pair_key, .keep_all = TRUE)

  pairs_sis <- df_sis |>
    slice_head(n = 50) |>
    transmute(
      layer = layer_label,
      pair_type = "Sister-Species (Same-Genus)",
      idx_a = species_idx, idx_b = nn1_species_idx,
      name_a = common_name, name_b = nb_name,
      fam_a = family_sci, fam_b = nb_fam,
      ord_a = order_name, ord_b = nb_ord,
      perch_cosine = nn1_sim_layer,
      geo_dist_km = round(geo_dist_km, 1),
      both_solo = both_solo,
      xc_a = as.character(xc_a), xc_b = as.character(xc_b),
      master_aud_a = aud_url, master_aud_b = nb_aud
    )

  out <- bind_rows(pairs_allo, pairs_symp, pairs_sis)
  n_clips <- length(unique(c(paste0(out$idx_a, "_", out$xc_a), paste0(out$idx_b, "_", out$xc_b))))
  cat(sprintf("[%s] Selected %d pairs (%d Allo [both_solo=%d], %d Symp [both_solo=%d], %d Sister) -> %d unique clips\n",
              layer_label, nrow(out),
              nrow(pairs_allo), sum(pairs_allo$both_solo),
              nrow(pairs_symp), sum(pairs_symp$both_solo),
              nrow(pairs_sis), n_clips))
  out
}

pairs_songs <- select_layer_pairs(m_songs, "Songs")
pairs_calls <- select_layer_pairs(m_calls, "Calls")
all_pairs <- bind_rows(pairs_songs, pairs_calls)

write_csv(all_pairs, "analysis/cache/session6_dtw_pairs_sc.csv")
cat(sprintf("Saved %d total targeted pairs to analysis/cache/session6_dtw_pairs_sc.csv\n", nrow(all_pairs)))
