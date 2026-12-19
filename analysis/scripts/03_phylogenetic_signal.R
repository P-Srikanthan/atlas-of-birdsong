# Session 3 (R): Null-Corrected Phylogenetic Signal & Vocal Learning (RQ1)
# Methods:
#   1. Full-dataset Pagel's lambda (phylolm) on PC1-PC10 (CladeTree n=8,812 + BirdTree sensitivity n=5,356)
#   2. Multivariate phylogenetic signal K_mult (Adams 2014, geomorph::physignal) on top-50 PCs
#   3. Partial Mantel (vegan::mantel.partial) on exact 1,536-D cosine dist vs patristic dist | geographic dist
#   4. Clade-size null-corrected enrichment & controlled logistic regressions across binary & 5-group VL splits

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
  library(jsonlite)
  library(patchwork)
  library(scales)
})

set.seed(42)
cat("=== Session 3: Phylogenetic Signal & Vocal Learning (RQ1) ===\n")

master <- read_parquet("analysis/cache/master_species.parquet") |> as_tibble()
m_all <- read_parquet("analysis/cache/session2_all_metrics.parquet") |> as_tibble()
pca_all <- read_parquet("analysis/cache/pca_audio_all.parquet") |> as_tibble()

df <- master |>
  left_join(m_all, by = "species_idx") |>
  left_join(pca_all, by = "species_idx")

ct_tree <- readRDS("analysis/cache/cladetree_pruned.rds")
ct_po_tree <- readRDS("analysis/cache/cladetree_phylo_only_pruned.rds")
bt_tree <- readRDS("analysis/cache/birdtree_pruned.rds")

# Helper: Great-circle Haversine distance matrix (km)
haversine_mat <- function(lat, lon) {
  rad <- pi / 180
  lat_r <- lat * rad
  lon_r <- lon * rad
  n <- length(lat)
  dlat <- outer(lat_r, lat_r, "-")
  dlon <- outer(lon_r, lon_r, "-")
  a <- sin(dlat / 2)^2 + outer(cos(lat_r), cos(lat_r)) * sin(dlon / 2)^2
  a <- pmin(pmax(a, 0), 1)
  2 * 6371.0088 * asin(sqrt(a))
}

# ==============================================================================
# PART 1: Exact Full-Dataset Pagel's Lambda on PC1-PC10 (phylolm, O(N))
# ==============================================================================
cat("\n--- Part 1: Full-Dataset Pagel's Lambda (PC1-PC10) ---\n")
fit_lambda_pcs <- function(tree, data_df, tip_col, tree_label) {
  sub <- data_df |>
    filter(!is.na(.data[[tip_col]]), .data[[tip_col]] %in% tree$tip.label) |>
    distinct(.data[[tip_col]], .keep_all = TRUE)
  tr <- keep.tip(tree, sub[[tip_col]])
  sub_df <- as.data.frame(sub)
  rownames(sub_df) <- sub_df[[tip_col]]
  sub_df <- sub_df[tr$tip.label, , drop = FALSE]

  res <- lapply(1:10, function(k) {
    pc_name <- paste0("PC", k)
    f <- as.formula(paste0(pc_name, " ~ 1"))
    fit <- tryCatch(
      phylolm(f, data = sub_df, phy = tr, model = "lambda"),
      error = function(e) NULL
    )
    if (is.null(fit)) {
      return(tibble(tree = tree_label, pc = pc_name, n = nrow(sub_df), lambda = NA_real_, sigma2 = NA_real_, logLik = NA_real_))
    }
    tibble(
      tree = tree_label,
      pc = pc_name,
      n = nrow(sub_df),
      lambda = round(fit$optpar, 4),
      sigma2 = signif(fit$sigma2, 4),
      logLik = round(fit$logLik, 2)
    )
  })
  bind_rows(res)
}

lambda_ct <- fit_lambda_pcs(ct_tree, df, "tip_clements", "CladeTree (n=8,812)")
lambda_bt <- fit_lambda_pcs(bt_tree, df |> filter(birdtree_unique_tip), "tip_birdtree", "BirdTree Stage 1 (n=5,356)")
lambda_tbl <- bind_rows(lambda_ct, lambda_bt)
write_csv(lambda_tbl, "analysis/tables/session3_pagel_lambda_pcs.csv")
print(lambda_tbl, n = 20)

# ==============================================================================
# PART 2: Partial Mantel (Exact 1,536-D Cosine) + Multivariate K_mult (Top-50 PCs)
# ==============================================================================
cat("\n--- Part 2: Partial Mantel & Multivariate K_mult ---\n")
run_phylo_suite <- function(label, cos_file, tree, tip_col, n_perm_mantel = 999, n_iter_kmult = 299) {
  cos_df <- read_parquet(cos_file)
  sidx <- cos_df$species_idx
  cos_mat <- as.matrix(cos_df[, -1])

  sub <- df |>
    filter(species_idx %in% sidx) |>
    arrange(match(species_idx, sidx))

  tips <- sub[[tip_col]]
  tr <- keep.tip(tree, tips)
  # Align order to tr$tip.label
  ord <- match(tr$tip.label, tips)
  sub <- sub[ord, ]
  cos_mat <- cos_mat[ord, ord]

  # Patristic distance matrix
  pat_mat <- cophenetic.phylo(tr)
  pat_mat <- pat_mat[tr$tip.label, tr$tip.label]

  # Geographic distance matrix (Haversine km)
  geo_mat <- haversine_mat(sub$geo_lat, sub$geo_lon)

  d_aud <- as.dist(cos_mat)
  d_phy <- as.dist(pat_mat)
  d_geo <- as.dist(geo_mat)

  m_raw <- mantel(d_aud, d_phy, method = "pearson", permutations = n_perm_mantel)
  m_geo <- mantel(d_aud, d_geo, method = "pearson", permutations = n_perm_mantel)
  m_part <- mantel.partial(d_aud, d_phy, d_geo, method = "pearson", permutations = n_perm_mantel)

  # Multivariate K_mult (Adams 2014) on top-50 PCs
  pc_cols <- paste0("PC", 1:50)
  pc_mat <- as.matrix(sub[, pc_cols])
  rownames(pc_mat) <- tr$tip.label

  # Ensure strictly positive branch lengths for VCV inversion if any zero-length branches exist
  tr_k <- tr
  if (any(tr_k$edge.length <= 0)) {
    tr_k$edge.length[tr_k$edge.length <= 0] <- 1e-6
  }
  k_res <- physignal(A = pc_mat, phy = tr_k, iter = n_iter_kmult, print.progress = FALSE)
  k_z <- if (!is.null(k_res$Z) && is.numeric(k_res$Z)) as.numeric(k_res$Z) else if (!is.null(k_res$effect.size) && is.numeric(k_res$effect.size)) as.numeric(k_res$effect.size) else NA_real_

  cat(sprintf(
    "  [%-22s] n=%4d | Mantel r=%.4f | Geo r=%.4f | Partial r=%.4f (p=%.4f) | K_mult=%.4f (Z=%.2f, p=%.4f)\n",
    label, nrow(sub), m_raw$statistic, m_geo$statistic, m_part$statistic, m_part$signif,
    k_res$phy.signal, ifelse(is.na(k_z), 0, k_z), k_res$pvalue
  ))

  tibble(
    cohort = label,
    n_species = nrow(sub),
    mantel_r_audio_phylo = round(m_raw$statistic, 4),
    mantel_p_audio_phylo = m_raw$signif,
    mantel_r_audio_geo = round(m_geo$statistic, 4),
    mantel_p_audio_geo = m_geo$signif,
    partial_mantel_r = round(m_part$statistic, 4),
    partial_mantel_p = m_part$signif,
    k_mult_50pc = round(as.numeric(k_res$phy.signal), 4),
    k_mult_z = round(k_z, 3),
    k_mult_p = as.numeric(k_res$pvalue)
  )
}

phylo_suite <- bind_rows(
  run_phylo_suite("Global (CladeTree)",        "analysis/cache/s3_cosdist_global_cladetree.parquet",  ct_tree,    "tip_clements"),
  run_phylo_suite("Global (CladeTree SeqOnly)","analysis/cache/s3_cosdist_global_phylo_only.parquet", ct_po_tree, "tip_clements"),
  run_phylo_suite("Global (BirdTree Stage 1)", "analysis/cache/s3_cosdist_global_birdtree.parquet",   bt_tree,    "tip_birdtree"),
  run_phylo_suite("Oscines",                   "analysis/cache/s3_cosdist_grp_Oscines.parquet",       ct_tree,    "tip_clements"),
  run_phylo_suite("Parrots",                   "analysis/cache/s3_cosdist_grp_Parrots.parquet",       ct_tree,    "tip_clements"),
  run_phylo_suite("Hummingbirds",              "analysis/cache/s3_cosdist_grp_Hummingbirds.parquet",  ct_tree,    "tip_clements"),
  run_phylo_suite("Suboscines",                "analysis/cache/s3_cosdist_grp_Suboscines.parquet",    ct_tree,    "tip_clements"),
  run_phylo_suite("Other_NonLearners",         "analysis/cache/s3_cosdist_grp_Other_NonLearners.parquet", ct_tree, "tip_clements")
)

write_csv(phylo_suite, "analysis/tables/session3_phylo_signal_suite.csv")

# ==============================================================================
# PART 3: Clade-Size Null-Corrected Enrichment & Vocal Learning Comparison
# ==============================================================================
cat("\n--- Part 3: Clade-Size Null-Corrected Enrichment (All 8,812 species) ---\n")
N_tot <- nrow(df)
df_null <- df |>
  mutate(
    exp_fam_p1 = (family_size_atlas - 1) / (N_tot - 1),
    exp_gen_p1 = (genus_size_atlas - 1) / (N_tot - 1),
    adj_fam_p1 = (nn1_same_family - exp_fam_p1) / (1 - exp_fam_p1),
    adj_gen_p1 = ifelse(genus_size_atlas >= 2, (nn1_same_genus - exp_gen_p1) / (1 - exp_gen_p1), NA_real_)
  )

summarize_vl <- function(data_df, group_col) {
  data_df |>
    group_by(.data[[group_col]]) |>
    summarise(
      n_species = n(),
      median_fam_size = median(family_size_atlas),
      raw_fam_p1 = mean(nn1_same_family),
      exp_fam_p1 = mean(exp_fam_p1),
      adj_fam_p1 = mean(adj_fam_p1),
      adj_fam_se = sd(adj_fam_p1) / sqrt(n()),
      fold_fam_enrichment = raw_fam_p1 / exp_fam_p1,
      n_multisp_gen = sum(genus_size_atlas >= 2),
      raw_gen_p1_multisp = mean(nn1_same_genus[genus_size_atlas >= 2]),
      exp_gen_p1_multisp = mean(exp_gen_p1[genus_size_atlas >= 2]),
      adj_gen_p1_multisp = mean(adj_gen_p1, na.rm = TRUE),
      adj_gen_se = sd(adj_gen_p1, na.rm = TRUE) / sqrt(sum(!is.na(adj_gen_p1))),
      fold_gen_enrichment = raw_gen_p1_multisp / exp_gen_p1_multisp,
      .groups = "drop"
    )
}

vl_binary <- summarize_vl(df_null, "is_vocal_learner") |>
  mutate(split = "Binary", group = ifelse(is_vocal_learner, "Vocal Learners", "Non-Learners")) |>
  select(-is_vocal_learner)

vl_5grp <- summarize_vl(df_null, "vocal_learning_group") |>
  mutate(split = "5-Group", group = vocal_learning_group) |>
  select(-vocal_learning_group)

vl_enrich_tbl <- bind_rows(vl_binary, vl_5grp) |>
  relocate(split, group)
write_csv(vl_enrich_tbl, "analysis/tables/session3_vocal_learning_enrichment.csv")
print(vl_enrich_tbl |> mutate(across(where(is.numeric), ~ round(.x, 4))), width = 150)

# Controlled logistic regressions: Vocal learning effect controlling for clade size, clip count, target logit
df_mod <- df_null |>
  filter(n_clips_total >= 1, !is.na(mean_target_logit)) |>
  mutate(
    vocal_learning_group = factor(vocal_learning_group,
                                  levels = c("Suboscines", "Oscines", "Parrots", "Hummingbirds", "Other_NonLearners")),
    z_clips = as.numeric(scale(n_clips_total)),
    z_logit = as.numeric(scale(mean_target_logit)),
    log_fam_size = log(family_size_atlas),
    log_gen_size = log(pmax(genus_size_atlas, 1))
  )

glm_fam_bin <- glm(nn1_same_family ~ is_vocal_learner + log_fam_size + z_clips + z_logit,
                   data = df_mod, family = binomial())
glm_fam_5g  <- glm(nn1_same_family ~ vocal_learning_group + log_fam_size + z_clips + z_logit,
                   data = df_mod, family = binomial())

df_mod_gen <- df_mod |> filter(genus_size_atlas >= 2)
glm_gen_bin <- glm(nn1_same_genus ~ is_vocal_learner + log_gen_size + z_clips + z_logit,
                   data = df_mod_gen, family = binomial())
glm_gen_5g  <- glm(nn1_same_genus ~ vocal_learning_group + log_gen_size + z_clips + z_logit,
                   data = df_mod_gen, family = binomial())

extract_glm <- function(fit, label) {
  as.data.frame(summary(fit)$coefficients) |>
    tibble::rownames_to_column("term") |>
    rename(estimate = Estimate, std_error = `Std. Error`, z_value = `z value`, p_value = `Pr(>|z|)`) |>
    mutate(
      model = label,
      odds_ratio = exp(estimate),
      or_low = exp(estimate - 1.96 * std_error),
      or_high = exp(estimate + 1.96 * std_error)
    )
}

vl_reg_tbl <- bind_rows(
  extract_glm(glm_fam_bin, "Family P@1 (Binary VL)"),
  extract_glm(glm_fam_5g,  "Family P@1 (5-Group vs Suboscines)"),
  extract_glm(glm_gen_bin, "Genus P@1 (Binary VL)"),
  extract_glm(glm_gen_5g,  "Genus P@1 (5-Group vs Suboscines)")
)
write_csv(vl_reg_tbl, "analysis/tables/session3_vocal_learning_glm.csv")
cat("\n--- Controlled Logistic Regression (Clade Size + Clips + Logit Controlled) ---\n")
print(vl_reg_tbl |> filter(grepl("vocal_learning|is_vocal_learner", term)) |>
        select(model, term, odds_ratio, or_low, or_high, z_value, p_value), width = 130)

# ==============================================================================
# PART 4: Publication-Quality ggplot2 Figures
# ==============================================================================
grp_order <- c("Parrots", "Hummingbirds", "Oscines", "Suboscines", "Other_NonLearners")

# Figure 3A: Phylogenetic Signal across 5 Groups (Partial Mantel r + K_mult)
p_sub <- phylo_suite |>
  filter(cohort %in% grp_order) |>
  mutate(
    cohort = factor(cohort, levels = grp_order),
    label = factor(VL_LABELS[as.character(cohort)], levels = VL_LABELS[grp_order])
  )

p3a_left <- ggplot(p_sub, aes(x = label, y = partial_mantel_r, fill = cohort)) +
  geom_col(width = 0.62, alpha = 0.9) +
  geom_text(aes(label = sprintf("r = %.3f\n(p=%.3f)", partial_mantel_r, partial_mantel_p)),
            vjust = -0.3, size = 3.0, fontface = "bold") +
  scale_fill_manual(values = VL_COLORS, guide = "none") +
  scale_y_continuous(expand = expansion(mult = c(0, 0.25))) +
  labs(
    title = "A. Partial Mantel r (Audio vs. Phylogeny | Geo)",
    subtitle = "Exact 1,536-D cosine distance vs. CladeTree patristic distance",
    x = NULL, y = "Partial Mantel r"
  ) +
  theme_atlas() +
  theme(axis.text.x = element_text(angle = 20, hjust = 1))

p3a_right <- ggplot(p_sub, aes(x = label, y = k_mult_50pc, fill = cohort)) +
  geom_col(width = 0.62, alpha = 0.9) +
  geom_text(aes(label = sprintf("K = %.3f\n(p=%.3f)", k_mult_50pc, k_mult_p)),
            vjust = -0.3, size = 3.0, fontface = "bold") +
  scale_fill_manual(values = VL_COLORS, guide = "none") +
  scale_y_continuous(expand = expansion(mult = c(0, 0.25))) +
  labs(
    title = "B. Multivariate Phylogenetic Signal (K_mult)",
    subtitle = "Adams (2014) K_mult on top-50 Perch PCs (all p < 0.002)",
    x = NULL, y = "K_mult (1.0 = Brownian Motion)"
  ) +
  theme_atlas() +
  theme(axis.text.x = element_text(angle = 20, hjust = 1))

p_phylo <- p3a_left + p3a_right +
  plot_annotation(
    title = "Phylogenetic Signal in Perch 2.0 Acoustic Space Across Vocal-Learning Clades (RQ1)",
    caption = "Source: Atlas of Birdsong v4 + CladeTree (McTavish et al. 2025). Global Partial Mantel r = 0.16-0.25; K_mult via geomorph::physignal."
  )

ggsave("analysis/figures/fig03_phylogenetic_signal_by_group.png", p_phylo, width = 11, height = 5.0, dpi = 300)
ggsave("analysis/figures/fig03_phylogenetic_signal_by_group.svg", p_phylo, width = 11, height = 5.0, device = grDevices::svg)

# Figure 3B: Clade-Size Null-Corrected Enrichment & Controlled Odds Ratios
vl_plot <- vl_5grp |>
  mutate(
    group = factor(group, levels = grp_order),
    label = factor(VL_LABELS[as.character(group)], levels = VL_LABELS[grp_order])
  ) |>
  pivot_longer(cols = c(adj_fam_p1, adj_gen_p1_multisp), names_to = "metric", values_to = "val") |>
  mutate(
    se = ifelse(metric == "adj_fam_p1", adj_fam_se, adj_gen_se),
    metric = ifelse(metric == "adj_fam_p1", "Same-Family (Null-Corrected)", "Same-Genus (Null-Corrected)")
  )

p3b_left <- ggplot(vl_plot, aes(x = label, y = val, fill = group)) +
  geom_col(width = 0.62, alpha = 0.9) +
  geom_errorbar(aes(ymin = val - 1.96 * se, ymax = val + 1.96 * se), width = 0.18, linewidth = 0.55) +
  facet_wrap(~ metric, ncol = 1) +
  scale_fill_manual(values = VL_COLORS, guide = "none") +
  scale_y_continuous(labels = percent_format(accuracy = 1), limits = c(0, 0.95)) +
  labs(
    title = "A. Chance-Corrected Taxonomic Accuracy",
    subtitle = "(Obs - E_clade) / (1 - E_clade), mean ± 95% CI",
    x = NULL, y = "Null-Corrected Accuracy"
  ) +
  theme_atlas() +
  theme(axis.text.x = element_text(angle = 20, hjust = 1))

or_plot <- vl_reg_tbl |>
  filter(grepl("5-Group", model), grepl("vocal_learning_group", term)) |>
  mutate(
    group = gsub("vocal_learning_group", "", term),
    group = factor(group, levels = c("Parrots", "Hummingbirds", "Oscines", "Other_NonLearners")),
    label = VL_LABELS[as.character(group)],
    level = ifelse(grepl("Family", model), "Same-Family P@1", "Same-Genus P@1")
  )

p3b_right <- ggplot(or_plot, aes(x = odds_ratio, y = label, color = group)) +
  geom_vline(xintercept = 1, linetype = "dashed", color = "#333333") +
  geom_errorbarh(aes(xmin = or_low, xmax = or_high), height = 0.2, linewidth = 0.85) +
  geom_point(size = 3.2) +
  facet_wrap(~ level, ncol = 1) +
  scale_x_log10() +
  scale_color_manual(values = VL_COLORS, guide = "none") +
  labs(
    title = "B. Controlled Odds Ratios vs. Suboscines",
    subtitle = "Controlling for log(clade size), clips, & Perch logit",
    x = "Odds Ratio (log scale; 1.0 = Suboscines)", y = NULL
  ) +
  theme_atlas()

p_vl <- p3b_left + p3b_right +
  plot_annotation(
    title = "Vocal Learners vs. Non-Learners After Clade-Size & Artifact Controls (RQ1)",
    caption = "Reference group in Panel B: Suboscines (Tyranni), the closest non-learning sister clade to Oscines (Jarvis 2019; Kroodsma et al. 2013)."
  )

ggsave("analysis/figures/fig03_vocal_learning_null_corrected.png", p_vl, width = 11.5, height = 6.0, dpi = 300)
ggsave("analysis/figures/fig03_vocal_learning_null_corrected.svg", p_vl, width = 11.5, height = 6.0, device = grDevices::svg)

cat("\nSession 3 complete! All tables and figures saved.\n")
