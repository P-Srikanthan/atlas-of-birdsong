# Session 3 (R): Separate Songs-Only (n=7,449) vs. Calls-Only (n=7,835)
# Null-Corrected Phylogenetic Signal (Partial Mantel, K_mult, Pagel's lambda) & Vocal Learning (RQ1).

source("analysis/scripts/_common.R")

suppressPackageStartupMessages({
  library(ape)
  library(phylolm)
  library(vegan)
  library(geomorph)
  library(arrow)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(ggplot2)
  library(patchwork)
  library(scales)
})

set.seed(42)
cat("=== Session 3 (Songs vs. Calls Separate): Phylo Signal & Vocal Learning ===\n")

master <- read_parquet("analysis/cache/master_species.parquet") |> as_tibble()
sc_meta <- read_parquet("analysis/cache/song_call_clip_meta.parquet") |> as_tibble()
master <- master |> left_join(sc_meta, by = "species_idx")

m_songs <- read_parquet("analysis/cache/session2_songs_metrics.parquet") |> as_tibble()
m_calls <- read_parquet("analysis/cache/session2_calls_metrics.parquet") |> as_tibble()
pca_songs <- read_parquet("analysis/cache/pca_audio_songs.parquet") |> as_tibble()
pca_calls <- read_parquet("analysis/cache/pca_audio_calls.parquet") |> as_tibble()

ct_tree    <- readRDS("analysis/cache/cladetree_pruned.rds")
ct_po_tree <- readRDS("analysis/cache/cladetree_phylo_only_pruned.rds")
bt_tree    <- readRDS("analysis/cache/birdtree_pruned.rds")

SC_COLORS <- c("Songs" = "#1f78b4", "Calls" = "#d95f02")

haversine_mat <- function(lat, lon) {
  rad <- pi / 180
  lat_r <- lat * rad
  lon_r <- lon * rad
  dlat <- outer(lat_r, lat_r, "-")
  dlon <- outer(lon_r, lon_r, "-")
  a <- sin(dlat / 2)^2 + outer(cos(lat_r), cos(lat_r)) * sin(dlon / 2)^2
  a <- pmin(pmax(a, 0), 1)
  2 * 6371.0088 * asin(sqrt(a))
}

prep_layer <- function(m_layer, pca_layer, layer_label) {
  m_layer |>
    left_join(master, by = "species_idx") |>
    left_join(pca_layer, by = "species_idx") |>
    add_count(genus, name = "genus_size_layer") |>
    add_count(family_sci, name = "family_size_layer") |>
    mutate(
      layer = layer_label,
      n_clips = if (layer_label == "Songs") n_clips_song else n_clips_call,
      solo_frac = if (layer_label == "Songs") solo_frac_song else solo_frac_call,
      target_logit = if (layer_label == "Songs") mean_target_logit_song else mean_target_logit_call
    )
}

df_songs <- prep_layer(m_songs, pca_songs, "Songs")
df_calls <- prep_layer(m_calls, pca_calls, "Calls")

# ==============================================================================
# PART 1: Clade-Size Null-Corrected Enrichment (Songs vs. Calls)
# ==============================================================================
cat("\n--- Part 1: Clade-Size Null-Corrected Enrichment ---\n")
compute_vl_enrichment <- function(df, layer_label) {
  N_tot <- nrow(df)
  df_n <- df |>
    mutate(
      exp_fam_p1 = (family_size_layer - 1) / (N_tot - 1),
      exp_gen_p1 = (genus_size_layer - 1) / (N_tot - 1),
      adj_fam_p1 = (nn1_same_family - exp_fam_p1) / (1 - exp_fam_p1),
      adj_gen_p1 = ifelse(genus_size_layer >= 2L, (nn1_same_genus - exp_gen_p1) / (1 - exp_gen_p1), NA_real_)
    )

  summ_grp <- function(group_col) {
    df_n |>
      group_by(.data[[group_col]]) |>
      summarise(
        n_species = n(),
        median_fam_size = median(family_size_layer),
        raw_fam_p1 = mean(nn1_same_family),
        exp_fam_p1 = mean(exp_fam_p1),
        adj_fam_se = sd(adj_fam_p1) / sqrt(n()),
        adj_fam_p1 = mean(adj_fam_p1),
        fold_fam_enrichment = raw_fam_p1 / exp_fam_p1,
        n_multisp_gen = sum(genus_size_layer >= 2L),
        raw_gen_p1_multisp = mean(nn1_same_genus[genus_size_layer >= 2L]),
        exp_gen_p1_multisp = mean(exp_gen_p1[genus_size_layer >= 2L]),
        adj_gen_se = sd(adj_gen_p1, na.rm = TRUE) / sqrt(sum(!is.na(adj_gen_p1))),
        adj_gen_p1_multisp = mean(adj_gen_p1, na.rm = TRUE),
        fold_gen_enrichment = raw_gen_p1_multisp / exp_gen_p1_multisp,
        .groups = "drop"
      ) |>
      relocate(adj_fam_p1, .before = adj_fam_se) |>
      relocate(adj_gen_p1_multisp, .before = adj_gen_se)
  }

  b <- summ_grp("is_vocal_learner") |>
    mutate(layer = layer_label, split = "Binary", group = ifelse(is_vocal_learner, "Vocal Learners", "Non-Learners")) |>
    select(-is_vocal_learner)

  g5 <- summ_grp("vocal_learning_group") |>
    mutate(layer = layer_label, split = "5-Group", group = vocal_learning_group) |>
    select(-vocal_learning_group)

  bind_rows(b, g5) |> relocate(layer, split, group)
}

vl_enrich_sc <- bind_rows(
  compute_vl_enrichment(df_songs, "Songs"),
  compute_vl_enrichment(df_calls, "Calls")
)
write_csv(vl_enrich_sc, "analysis/tables/session3_vocal_learning_enrichment_sc.csv")
print(vl_enrich_sc |> mutate(across(where(is.numeric), ~ round(.x, 4))), n = 20, width = 150)

# ==============================================================================
# PART 2: Controlled Logistic Regressions (Clade Size + Clips 1-3 + Logit + Solo)
# ==============================================================================
cat("\n--- Part 2: Controlled Vocal-Learning GLMs ---\n")
run_vl_glms <- function(df, layer_label) {
  df_mod <- df |>
    filter(n_clips %in% 1:3, !is.na(target_logit), !is.na(solo_frac)) |>
    mutate(
      vocal_learning_group = factor(vocal_learning_group,
                                    levels = c("Suboscines", "Oscines", "Parrots", "Hummingbirds", "Other_NonLearners")),
      z_clips = as.numeric(scale(n_clips)),
      z_logit = as.numeric(scale(target_logit)),
      z_solo  = as.numeric(scale(solo_frac)),
      log_fam_size = log(family_size_layer),
      log_gen_size = log(pmax(genus_size_layer, 1L))
    )

  glm_fam_bin <- glm(nn1_same_family ~ is_vocal_learner + log_fam_size + z_clips + z_logit + z_solo,
                     data = df_mod, family = binomial())
  glm_fam_5g  <- glm(nn1_same_family ~ vocal_learning_group + log_fam_size + z_clips + z_logit + z_solo,
                     data = df_mod, family = binomial())

  df_mod_gen <- df_mod |> filter(genus_size_layer >= 2L)
  glm_gen_bin <- glm(nn1_same_genus ~ is_vocal_learner + log_gen_size + z_clips + z_logit + z_solo,
                     data = df_mod_gen, family = binomial())
  glm_gen_5g  <- glm(nn1_same_genus ~ vocal_learning_group + log_gen_size + z_clips + z_logit + z_solo,
                     data = df_mod_gen, family = binomial())

  ext <- function(fit, label, n_obs) {
    as.data.frame(summary(fit)$coefficients) |>
      tibble::rownames_to_column("term") |>
      as_tibble() |>
      rename(estimate = Estimate, std_error = `Std. Error`, z_value = `z value`, p_value = `Pr(>|z|)`) |>
      mutate(
        layer = layer_label,
        model = label,
        n = n_obs,
        odds_ratio = exp(estimate),
        or_low = exp(estimate - 1.96 * std_error),
        or_high = exp(estimate + 1.96 * std_error)
      ) |>
      relocate(layer, model, n, term)
  }

  bind_rows(
    ext(glm_fam_bin, "Family P@1 (Binary VL)", nrow(df_mod)),
    ext(glm_fam_5g,  "Family P@1 (5-Group vs Suboscines)", nrow(df_mod)),
    ext(glm_gen_bin, "Genus P@1 (Binary VL)", nrow(df_mod_gen)),
    ext(glm_gen_5g,  "Genus P@1 (5-Group vs Suboscines)", nrow(df_mod_gen))
  )
}

vl_glm_sc <- bind_rows(
  run_vl_glms(df_songs, "Songs"),
  run_vl_glms(df_calls, "Calls")
)
write_csv(vl_glm_sc, "analysis/tables/session3_vocal_learning_glm_sc.csv")
print(vl_glm_sc |> filter(grepl("vocal_learning|is_vocal_learner", term)) |>
        select(layer, model, term, odds_ratio, or_low, or_high, z_value, p_value), n = 30, width = 140)

# ==============================================================================
# PART 3: Phylogenetic Signal Suite (Partial Mantel + K_mult + Pagel's Lambda)
# ==============================================================================
cat("\n--- Part 3: Phylogenetic Signal Suite (Partial Mantel, K_mult, Pagel's Lambda) ---\n")

compute_lambda_summary <- function(tree, data_df, tip_col) {
  sub <- data_df |>
    filter(!is.na(.data[[tip_col]]), .data[[tip_col]] %in% tree$tip.label) |>
    distinct(.data[[tip_col]], .keep_all = TRUE)
  tr <- keep.tip(tree, sub[[tip_col]])
  sub_df <- as.data.frame(sub)
  rownames(sub_df) <- sub_df[[tip_col]]
  sub_df <- sub_df[tr$tip.label, , drop = FALSE]

  lams <- sapply(1:5, function(k) {
    fit <- tryCatch(
      phylolm(as.formula(paste0("PC", k, " ~ 1")), data = sub_df, phy = tr, model = "lambda"),
      error = function(e) NULL
    )
    if (is.null(fit)) NA_real_ else as.numeric(fit$optpar)
  })
  list(
    n_lambda = nrow(sub_df),
    lambda_pc1 = round(lams[1], 4),
    lambda_pc2 = round(lams[2], 4),
    lambda_pc3 = round(lams[3], 4),
    lambda_median_pc1_5 = round(median(lams, na.rm = TRUE), 4),
    lambda_min_pc1_5 = round(min(lams, na.rm = TRUE), 4),
    lambda_max_pc1_5 = round(max(lams, na.rm = TRUE), 4)
  )
}

run_phylo_row <- function(layer_label, cohort_label, cos_file, full_df, lambda_sub_df, tree, tip_col,
                          n_perm_mantel = 999, n_iter_kmult = 299) {
  cos_df <- read_parquet(cos_file)
  sidx <- cos_df$species_idx
  cos_mat <- as.matrix(cos_df[, -1])

  sub <- full_df |>
    filter(species_idx %in% sidx) |>
    arrange(match(species_idx, sidx))

  tips <- sub[[tip_col]]
  tr <- keep.tip(tree, tips)
  ord <- match(tr$tip.label, tips)
  sub <- sub[ord, ]
  cos_mat <- cos_mat[ord, ord]

  pat_mat <- cophenetic.phylo(tr)[tr$tip.label, tr$tip.label]
  geo_mat <- haversine_mat(sub$geo_lat, sub$geo_lon)

  d_aud <- as.dist(cos_mat)
  d_phy <- as.dist(pat_mat)
  d_geo <- as.dist(geo_mat)

  m_raw  <- mantel(d_aud, d_phy, method = "pearson", permutations = n_perm_mantel)
  m_geo  <- mantel(d_aud, d_geo, method = "pearson", permutations = n_perm_mantel)
  m_part <- mantel.partial(d_aud, d_phy, d_geo, method = "pearson", permutations = n_perm_mantel)

  pc_mat <- as.matrix(sub[, paste0("PC", 1:50)])
  rownames(pc_mat) <- tr$tip.label
  tr_k <- tr
  if (any(tr_k$edge.length <= 0)) tr_k$edge.length[tr_k$edge.length <= 0] <- 1e-6
  k_res <- physignal(A = pc_mat, phy = tr_k, iter = n_iter_kmult, print.progress = FALSE)
  k_z <- if (!is.null(k_res$Z) && is.numeric(k_res$Z)) as.numeric(k_res$Z) else NA_real_

  lam <- compute_lambda_summary(tree, lambda_sub_df, tip_col)

  cat(sprintf(
    "  [%-5s | %-24s] n=%4d | PartMantel r=%.4f (p=%.3f) | K_mult=%.4f (p=%.3f) | lam(PC1-5 med)=%.3f (n_lam=%d)\n",
    layer_label, cohort_label, nrow(sub), m_part$statistic, m_part$signif,
    k_res$phy.signal, k_res$pvalue, lam$lambda_median_pc1_5, lam$n_lambda
  ))

  tibble(
    layer = layer_label,
    cohort = cohort_label,
    n_mantel_kmult = nrow(sub),
    mantel_r_audio_phylo = round(m_raw$statistic, 4),
    mantel_p_audio_phylo = m_raw$signif,
    mantel_r_audio_geo = round(m_geo$statistic, 4),
    mantel_p_audio_geo = m_geo$signif,
    partial_mantel_r = round(m_part$statistic, 4),
    partial_mantel_p = m_part$signif,
    k_mult_50pc = round(as.numeric(k_res$phy.signal), 4),
    k_mult_z = round(k_z, 3),
    k_mult_p = as.numeric(k_res$pvalue),
    n_lambda = lam$n_lambda,
    lambda_pc1 = lam$lambda_pc1,
    lambda_pc2 = lam$lambda_pc2,
    lambda_pc3 = lam$lambda_pc3,
    lambda_median_pc1_5 = lam$lambda_median_pc1_5,
    lambda_min_pc1_5 = lam$lambda_min_pc1_5,
    lambda_max_pc1_5 = lam$lambda_max_pc1_5
  )
}

run_layer_suite <- function(df, layer_label, tag) {
  bind_rows(
    run_phylo_row(layer_label, "Global (CladeTree)",        sprintf("analysis/cache/sc_cosdist_global_cladetree_%s.parquet", tag),  df, df, ct_tree, "tip_clements"),
    run_phylo_row(layer_label, "Global (CladeTree SeqOnly)",sprintf("analysis/cache/sc_cosdist_global_phylo_only_%s.parquet", tag), df, df |> filter(in_cladetree_phylo_only), ct_po_tree, "tip_clements"),
    run_phylo_row(layer_label, "Global (BirdTree Stage 1)", sprintf("analysis/cache/sc_cosdist_global_birdtree_%s.parquet", tag),   df, df |> filter(birdtree_unique_tip), bt_tree, "tip_birdtree"),
    run_phylo_row(layer_label, "Oscines",                   sprintf("analysis/cache/sc_cosdist_grp_Oscines_%s.parquet", tag),       df, df |> filter(vocal_learning_group == "Oscines"), ct_tree, "tip_clements"),
    run_phylo_row(layer_label, "Parrots",                   sprintf("analysis/cache/sc_cosdist_grp_Parrots_%s.parquet", tag),       df, df |> filter(vocal_learning_group == "Parrots"), ct_tree, "tip_clements"),
    run_phylo_row(layer_label, "Hummingbirds",              sprintf("analysis/cache/sc_cosdist_grp_Hummingbirds_%s.parquet", tag),  df, df |> filter(vocal_learning_group == "Hummingbirds"), ct_tree, "tip_clements"),
    run_phylo_row(layer_label, "Suboscines",                sprintf("analysis/cache/sc_cosdist_grp_Suboscines_%s.parquet", tag),    df, df |> filter(vocal_learning_group == "Suboscines"), ct_tree, "tip_clements"),
    run_phylo_row(layer_label, "Other_NonLearners",         sprintf("analysis/cache/sc_cosdist_grp_Other_NonLearners_%s.parquet", tag), df, df |> filter(vocal_learning_group == "Other_NonLearners"), ct_tree, "tip_clements")
  )
}

phylo_suite_sc <- bind_rows(
  run_layer_suite(df_songs, "Songs", "song"),
  run_layer_suite(df_calls, "Calls", "call")
)
write_csv(phylo_suite_sc, "analysis/tables/session3_phylo_signal_suite_sc.csv")

# ==============================================================================
# PART 4: Publication-Quality Figure (fig03_vocal_learning_sc.svg)
# ==============================================================================
grp_order <- c("Parrots", "Hummingbirds", "Oscines", "Suboscines", "Other_NonLearners")

# Panel A: Null-corrected Family & Genus P@1 (Songs vs Calls)
vl_p <- vl_enrich_sc |>
  filter(split == "5-Group") |>
  mutate(
    group = factor(group, levels = grp_order),
    label = factor(VL_LABELS[as.character(group)], levels = VL_LABELS[grp_order]),
    layer = factor(layer, levels = c("Songs", "Calls"))
  ) |>
  pivot_longer(cols = c(adj_fam_p1, adj_gen_p1_multisp), names_to = "metric", values_to = "val") |>
  mutate(
    se = ifelse(metric == "adj_fam_p1", adj_fam_se, adj_gen_se),
    metric = ifelse(metric == "adj_fam_p1", "Same-Family (Null-Corrected)", "Same-Genus (Null-Corrected)")
  )

p_a <- ggplot(vl_p, aes(x = label, y = val, fill = layer)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.64, alpha = 0.9) +
  geom_errorbar(aes(ymin = val - 1.96 * se, ymax = val + 1.96 * se),
                position = position_dodge(width = 0.72), width = 0.18, linewidth = 0.5) +
  facet_wrap(~ metric, ncol = 1) +
  scale_fill_manual(values = SC_COLORS) +
  scale_y_continuous(labels = percent_format(accuracy = 1), limits = c(0, 0.92)) +
  labs(
    title = "A. Null-Corrected Taxonomic Accuracy",
    subtitle = "(Obs - E_clade) / (1 - E_clade), Songs vs. Calls",
    x = NULL, y = "Null-Corrected Accuracy", fill = "Layer"
  ) +
  theme_atlas() +
  theme(axis.text.x = element_text(angle = 20, hjust = 1), legend.position = "top")

# Panel B: Controlled Odds Ratios vs Suboscines (Songs vs Calls)
or_p <- vl_glm_sc |>
  filter(grepl("5-Group", model), grepl("vocal_learning_group", term)) |>
  mutate(
    group = gsub("vocal_learning_group", "", term),
    group = factor(group, levels = c("Other_NonLearners", "Oscines", "Hummingbirds", "Parrots")),
    label = factor(VL_LABELS[as.character(group)], levels = VL_LABELS[c("Other_NonLearners", "Oscines", "Hummingbirds", "Parrots")]),
    level = ifelse(grepl("Family", model), "Same-Family P@1", "Same-Genus P@1"),
    layer = factor(layer, levels = c("Songs", "Calls"))
  )

p_b <- ggplot(or_p, aes(x = odds_ratio, y = label, color = layer)) +
  geom_vline(xintercept = 1, linetype = "dashed", color = "#333333") +
  geom_errorbar(aes(xmin = or_low, xmax = or_high), orientation = "y",
                position = position_dodge(width = 0.45), width = 0.18, linewidth = 0.8) +
  geom_point(position = position_dodge(width = 0.45), size = 2.8) +
  facet_wrap(~ level, ncol = 1) +
  scale_x_log10() +
  scale_color_manual(values = SC_COLORS) +
  labs(
    title = "B. Controlled Odds Ratios vs. Suboscines",
    subtitle = "Controlling for log(clade size), clips (1-3), logit, & solo",
    x = "Odds Ratio (log scale; 1.0 = Suboscines)", y = NULL, color = "Layer"
  ) +
  theme_atlas() +
  theme(legend.position = "top")

# Panel C: Partial Mantel r across 5 clades (Songs vs Calls)
pm_p <- phylo_suite_sc |>
  filter(cohort %in% grp_order) |>
  mutate(
    cohort = factor(cohort, levels = grp_order),
    label = factor(VL_LABELS[as.character(cohort)], levels = VL_LABELS[grp_order]),
    layer = factor(layer, levels = c("Songs", "Calls"))
  )

p_c <- ggplot(pm_p, aes(x = label, y = partial_mantel_r, fill = layer)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.64, alpha = 0.9) +
  geom_text(aes(label = sprintf("%.2f", partial_mantel_r)),
            position = position_dodge(width = 0.72), vjust = -0.35, size = 2.6, fontface = "bold") +
  scale_fill_manual(values = SC_COLORS) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.22))) +
  labs(
    title = "C. Partial Mantel r (Audio vs. Phylogeny | Geo)",
    subtitle = "Exact 1,536-D cosine distance vs. CladeTree",
    x = NULL, y = "Partial Mantel r", fill = "Layer"
  ) +
  theme_atlas() +
  theme(axis.text.x = element_text(angle = 20, hjust = 1), legend.position = "top")

p_vl_sc <- (p_a | p_b) / p_c +
  plot_layout(heights = c(1.35, 0.85)) +
  plot_annotation(
    title = "Vocal Learning & Phylogenetic Signal: Songs-Only (n=7,449) vs. Calls-Only (n=7,835)",
    caption = "Source: Atlas of Birdsong v4 + CladeTree (McTavish et al. 2025). Strict Song/Call separation with no combined centroids."
  )

ggsave("analysis/figures/fig03_vocal_learning_sc.svg", p_vl_sc, width = 12.2, height = 9.0, device = grDevices::svg)

cat("\nSession 3 (Songs vs. Calls) complete!\n")
