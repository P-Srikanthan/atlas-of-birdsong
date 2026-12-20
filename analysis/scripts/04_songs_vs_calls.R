# Session 4 (R): Songs vs. Calls Evolutionary Asymmetry (RQ3)
# Strict paired comparison on n=7,178 species having BOTH Song and Call 1,536-D embeddings.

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
cat("=== Session 4: Songs vs. Calls Evolutionary Asymmetry (RQ3) ===\n")

master <- read_parquet("analysis/cache/master_species.parquet") |> as_tibble()
paired <- read_parquet("analysis/cache/session4_paired_metrics.parquet") |> as_tibble()
pca_s  <- read_parquet("analysis/cache/pca_audio_songs.parquet") |> as_tibble()
pca_c  <- read_parquet("analysis/cache/pca_audio_calls.parquet") |> as_tibble()
ct_tree <- readRDS("analysis/cache/cladetree_pruned.rds")

df <- master |> inner_join(paired, by = "species_idx")
cat(sprintf("Loaded paired dataset: %d species\n", nrow(df)))

# Helper: Haversine km
haversine_mat <- function(lat, lon) {
  rad <- pi / 180
  lat_r <- lat * rad; lon_r <- lon * rad
  dlat <- outer(lat_r, lat_r, "-"); dlon <- outer(lon_r, lon_r, "-")
  a <- pmin(pmax(sin(dlat / 2)^2 + outer(cos(lat_r), cos(lat_r)) * sin(dlon / 2)^2, 0), 1)
  2 * 6371.0088 * asin(sqrt(a))
}

# ==============================================================================
# PART 1: Paired McNemar Tests + Clip-Count-Matched Control (Overall & 5 Groups)
# ==============================================================================
mcnemar_summary <- function(sub_df, label) {
  n <- nrow(sub_df)
  tab_fam <- table(factor(sub_df$song_nn1_fam, levels = c(0, 1)),
                   factor(sub_df$call_nn1_fam, levels = c(0, 1)))
  mc_fam <- mcnemar.test(tab_fam)

  sub_g <- sub_df |> filter(genus_size_atlas >= 2)
  tab_gen <- table(factor(sub_g$song_nn1_gen, levels = c(0, 1)),
                   factor(sub_g$call_nn1_gen, levels = c(0, 1)))
  mc_gen <- mcnemar.test(tab_gen)

  tibble(
    group = label,
    n_species = n,
    mean_clips_song = round(mean(sub_df$n_clips_song), 2),
    mean_clips_call = round(mean(sub_df$n_clips_call), 2),
    song_fam_p1 = round(100 * mean(sub_df$song_nn1_fam), 2),
    call_fam_p1 = round(100 * mean(sub_df$call_nn1_fam), 2),
    diff_fam_pp = round(100 * (mean(sub_df$song_nn1_fam) - mean(sub_df$call_nn1_fam)), 2),
    mcnemar_fam_p = mc_fam$p.value,
    song_gen_p1 = round(100 * mean(sub_g$song_nn1_gen), 2),
    call_gen_p1 = round(100 * mean(sub_g$call_nn1_gen), 2),
    diff_gen_pp = round(100 * (mean(sub_g$song_nn1_gen) - mean(sub_g$call_nn1_gen)), 2),
    mcnemar_gen_p = mc_gen$p.value,
    median_self_sim = round(median(sub_df$song_call_self_sim), 4)
  )
}

grp_order <- c("Oscines", "Parrots", "Hummingbirds", "Suboscines", "Other_NonLearners")
mcnemar_tbl <- bind_rows(
  mcnemar_summary(df, "All Paired Species"),
  mcnemar_summary(df |> filter(n_clips_song == n_clips_call), "Clip-Count-Matched (n_song == n_call)"),
  mcnemar_summary(df |> filter(n_clips_song == 3 & n_clips_call == 3), "Exact 3-vs-3 Clips"),
  bind_rows(lapply(grp_order, function(g) mcnemar_summary(df |> filter(vocal_learning_group == g), g)))
)
write_csv(mcnemar_tbl, "analysis/tables/session4_mcnemar_summary.csv")
cat("\n--- Part 1: Paired Songs vs. Calls McNemar Tests ---\n")
print(mcnemar_tbl, width = 150)

# Order-level Song vs Call asymmetry (Orders with n >= 30 paired species)
order_tbl <- df |>
  group_by(order_name) |>
  filter(n() >= 30) |>
  summarise(
    n_species = n(),
    song_fam_p1 = round(100 * mean(song_nn1_fam), 2),
    call_fam_p1 = round(100 * mean(call_nn1_fam), 2),
    diff_fam_pp = round(100 * (mean(song_nn1_fam) - mean(call_nn1_fam)), 2),
    median_self_sim = round(median(song_call_self_sim), 4),
    mean_clips_diff = round(mean(n_clips_song - n_clips_call), 2),
    p_val = mcnemar.test(table(factor(song_nn1_fam, levels = c(0, 1)),
                               factor(call_nn1_fam, levels = c(0, 1))))$p.value,
    .groups = "drop"
  ) |>
  arrange(desc(diff_fam_pp))

write_csv(order_tbl, "analysis/tables/session4_order_asymmetry.csv")
cat("\n--- Top Orders by Song - Call Family P@1 Gap (n >= 30) ---\n")
print(order_tbl, n = 25, width = 130)

# ==============================================================================
# PART 2: Paired Full-Dataset Pagel's Lambda on PC1-PC10 (Songs vs. Calls)
# ==============================================================================
cat("\n--- Part 2: Paired Full-Dataset Pagel's Lambda (n=7,178) ---\n")
tr_paired <- keep.tip(ct_tree, df$tip_clements)

fit_lambda_layer <- function(pca_df, layer_label) {
  sub <- df |>
    select(species_idx, tip_clements) |>
    inner_join(pca_df, by = "species_idx")
  sub_df <- as.data.frame(sub)
  rownames(sub_df) <- sub_df$tip_clements
  sub_df <- sub_df[tr_paired$tip.label, , drop = FALSE]

  bind_rows(lapply(1:10, function(k) {
    pc <- paste0("PC", k)
    fit <- tryCatch(phylolm(as.formula(paste0(pc, " ~ 1")), data = sub_df, phy = tr_paired, model = "lambda"),
                    error = function(e) NULL)
    tibble(
      layer = layer_label, pc = pc, n = nrow(sub_df),
      lambda = if (is.null(fit)) NA_real_ else round(fit$optpar, 4),
      sigma2 = if (is.null(fit)) NA_real_ else signif(fit$sigma2, 4)
    )
  }))
}

lambda_sc <- bind_rows(
  fit_lambda_layer(pca_s, "Songs"),
  fit_lambda_layer(pca_c, "Calls")
)
write_csv(lambda_sc, "analysis/tables/session4_pagel_lambda_song_call.csv")
print(lambda_sc |> pivot_wider(names_from = layer, values_from = c(lambda, sigma2)), n = 10)

# ==============================================================================
# PART 3: Paired Partial Mantel & K_mult (Songs vs. Calls across Global & 5 Groups)
# ==============================================================================
cat("\n--- Part 3: Paired Partial Mantel & K_mult (Songs vs. Calls) ---\n")
run_sc_phylo <- function(cohort_label, vocal_type, cos_file, pca_df, n_perm_mantel = 999, n_iter_k = 199) {
  cos_df <- read_parquet(cos_file)
  sidx <- cos_df$species_idx
  cos_mat <- as.matrix(cos_df[, -1])

  sub <- df |>
    filter(species_idx %in% sidx) |>
    arrange(match(species_idx, sidx)) |>
    left_join(pca_df, by = "species_idx")

  tr <- keep.tip(ct_tree, sub$tip_clements)
  ord <- match(tr$tip.label, sub$tip_clements)
  sub <- sub[ord, ]
  cos_mat <- cos_mat[ord, ord]

  pat_mat <- cophenetic.phylo(tr)[tr$tip.label, tr$tip.label]
  geo_mat <- haversine_mat(sub$geo_lat, sub$geo_lon)

  m_raw  <- mantel(as.dist(cos_mat), as.dist(pat_mat), method = "pearson", permutations = n_perm_mantel)
  m_part <- mantel.partial(as.dist(cos_mat), as.dist(pat_mat), as.dist(geo_mat),
                           method = "pearson", permutations = n_perm_mantel)

  pc_mat <- as.matrix(sub[, paste0("PC", 1:50)])
  rownames(pc_mat) <- tr$tip.label
  tr_k <- tr
  if (any(tr_k$edge.length <= 0)) tr_k$edge.length[tr_k$edge.length <= 0] <- 1e-6
  k_res <- physignal(A = pc_mat, phy = tr_k, iter = n_iter_k, print.progress = FALSE)

  cat(sprintf("  [%-18s | %-5s] n=%4d | Partial r=%.4f (p=%.3f) | K_mult=%.4f (p=%.3f)\n",
              cohort_label, vocal_type, nrow(sub), m_part$statistic, m_part$signif,
              as.numeric(k_res$phy.signal), as.numeric(k_res$pvalue)))

  tibble(
    cohort = cohort_label,
    vocal_type = vocal_type,
    n_species = nrow(sub),
    mantel_r = round(m_raw$statistic, 4),
    partial_mantel_r = round(m_part$statistic, 4),
    partial_mantel_p = m_part$signif,
    k_mult_50pc = round(as.numeric(k_res$phy.signal), 4),
    k_mult_p = as.numeric(k_res$pvalue)
  )
}

sc_phylo_rows <- list(
  run_sc_phylo("Global Paired", "Songs", "analysis/cache/s4_cosdist_global_song.parquet", pca_s),
  run_sc_phylo("Global Paired", "Calls", "analysis/cache/s4_cosdist_global_call.parquet", pca_c)
)
for (g in grp_order) {
  sc_phylo_rows[[length(sc_phylo_rows) + 1]] <- run_sc_phylo(g, "Songs", paste0("analysis/cache/s4_cosdist_grp_", g, "_song.parquet"), pca_s)
  sc_phylo_rows[[length(sc_phylo_rows) + 1]] <- run_sc_phylo(g, "Calls", paste0("analysis/cache/s4_cosdist_grp_", g, "_call.parquet"), pca_c)
}
sc_phylo_tbl <- bind_rows(sc_phylo_rows)
write_csv(sc_phylo_tbl, "analysis/tables/session4_phylo_song_vs_call.csv")

# ==============================================================================
# PART 4: Publication-Quality ggplot2 Figures
# ==============================================================================
# Figure 4A: Paired Songs vs Calls across 5 Vocal-Learning Groups
mc_plot <- mcnemar_tbl |>
  filter(group %in% grp_order) |>
  mutate(group = factor(group, levels = c("Parrots", "Hummingbirds", "Oscines", "Suboscines", "Other_NonLearners")),
         label = factor(VL_LABELS[as.character(group)], levels = VL_LABELS[c("Parrots", "Hummingbirds", "Oscines", "Suboscines", "Other_NonLearners")]))

p4a_acc <- mc_plot |>
  select(label, Songs = song_fam_p1, Calls = call_fam_p1) |>
  pivot_longer(cols = c(Songs, Calls), names_to = "vocal_type", values_to = "p1") |>
  ggplot(aes(x = label, y = p1 / 100, fill = vocal_type)) +
  geom_col(position = position_dodge(width = 0.68), width = 0.6, alpha = 0.9) +
  geom_text(aes(label = sprintf("%.1f%%", p1)), position = position_dodge(width = 0.68),
            vjust = -0.35, size = 2.8, fontface = "bold") +
  scale_fill_manual(values = c("Songs" = "#1f78b4", "Calls" = "#ff7f00")) +
  scale_y_continuous(labels = percent_format(accuracy = 1), limits = c(0, 0.90)) +
  labs(
    title = "A. Paired Same-Family P@1 (Songs vs. Calls)",
    subtitle = "Exact same n=7,178 species in 1,536-D Perch space",
    x = NULL, y = "Same-Family P@1", fill = NULL
  ) +
  theme_atlas() +
  theme(axis.text.x = element_text(angle = 22, hjust = 1), legend.position = "top",
        plot.margin = margin(5, 5, 5, 22))

p4a_k <- sc_phylo_tbl |>
  filter(cohort %in% grp_order) |>
  mutate(cohort = factor(cohort, levels = c("Parrots", "Hummingbirds", "Oscines", "Suboscines", "Other_NonLearners")),
         label = factor(VL_LABELS[as.character(cohort)], levels = VL_LABELS[c("Parrots", "Hummingbirds", "Oscines", "Suboscines", "Other_NonLearners")])) |>
  ggplot(aes(x = label, y = partial_mantel_r, fill = vocal_type)) +
  geom_col(position = position_dodge(width = 0.68), width = 0.6, alpha = 0.9) +
  geom_text(aes(label = sprintf("%.3f", partial_mantel_r)), position = position_dodge(width = 0.68),
            vjust = -0.35, size = 2.8, fontface = "bold") +
  scale_fill_manual(values = c("Songs" = "#1f78b4", "Calls" = "#ff7f00")) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.22))) +
  labs(
    title = "B. Paired Partial Mantel r (Phylo | Geo)",
    subtitle = "1,536-D cosine vs. CladeTree patristic distance",
    x = NULL, y = "Partial Mantel r", fill = NULL
  ) +
  theme_atlas() +
  theme(axis.text.x = element_text(angle = 22, hjust = 1), legend.position = "top")

p4_main <- p4a_acc + p4a_k +
  plot_annotation(
    title = "Songs vs. Calls Evolutionary Asymmetry Across Vocal-Learning Clades",
    caption = "Source: Atlas of Birdsong paired Song & Call 1,536-D centroids (n=7,178) + CladeTree (McTavish et al. 2025)."
  )

ggsave("analysis/figures/fig04_songs_vs_calls_phylo.png", p4_main, width = 11.5, height = 5.2, dpi = 300)
ggsave("analysis/figures/fig04_songs_vs_calls_phylo.svg", p4_main, width = 11.5, height = 5.2, device = grDevices::svg)

# Figure 4B: Order-Level Dumbbell (Songs vs Calls Same-Family P@1)
ord_plot <- order_tbl |>
  mutate(order_label = sprintf("%s (n=%d)", order_name, n_species),
         order_label = factor(order_label, levels = rev(order_label)))

p4_ord <- ggplot(ord_plot) +
  geom_segment(aes(x = call_fam_p1 / 100, xend = song_fam_p1 / 100, y = order_label, yend = order_label),
               color = "#888888", linewidth = 0.9) +
  geom_point(aes(x = song_fam_p1 / 100, y = order_label, color = "Songs"), size = 3.2) +
  geom_point(aes(x = call_fam_p1 / 100, y = order_label, color = "Calls"), size = 3.2) +
  geom_point(data = filter(ord_plot, diff_fam_pp == 0),
             aes(x = song_fam_p1 / 100, y = order_label),
             shape = 21, fill = "#ff7f00", color = "#1f78b4", stroke = 1.6, size = 3.8) +
  geom_text(data = filter(ord_plot, diff_fam_pp == 0),
            aes(x = song_fam_p1 / 100, y = order_label, label = sprintf("Tie (%.1f%%)", song_fam_p1)),
            hjust = -0.22, size = 2.8, color = "#444444", fontface = "italic") +
  scale_x_continuous(labels = percent_format(accuracy = 1), expand = expansion(mult = c(0.05, 0.14))) +
  scale_color_manual(values = c("Songs" = "#1f78b4", "Calls" = "#ff7f00")) +
  labs(
    title = "Songs vs. Calls Same-Family Clustering Across Major Avian Orders",
    subtitle = "Ordered by Song minus Call gap (paired species only, Orders with n >= 30)",
    x = "Same-Family Top-1 Accuracy (1,536-D Perch space)",
    y = NULL, color = NULL,
    caption = "Blue = Songs; Orange = Calls. Positive gap (blue right of orange) = stronger family clustering in Songs."
  ) +
  theme_atlas() +
  theme(legend.position = "top")

ggsave("analysis/figures/fig04_songs_vs_calls_by_order.png", p4_ord, width = 9.0, height = 6.5, dpi = 300)
ggsave("analysis/figures/fig04_songs_vs_calls_by_order.svg", p4_ord, width = 9.0, height = 6.5, device = grDevices::svg)

cat("\nSession 4 complete! All tables and figures saved.\n")
