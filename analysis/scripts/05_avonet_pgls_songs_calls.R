# Session 5 (R): Separate Songs-Only (n=7,449) vs. Calls-Only (n=7,835)
# AVONET Morphological & Ecological Drivers via PGLS (Pagel's lambda) & 1,536-D Partial Mantel (RQ4).

source("analysis/scripts/_common.R")

suppressPackageStartupMessages({
  library(ape)
  library(phylolm)
  library(vegan)
  library(arrow)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(ggplot2)
  library(patchwork)
  library(scales)
})

set.seed(42)
cat("=== Session 5 (Songs vs. Calls Separate): AVONET PGLS & 1,536-D Partial Mantel ===\n")

master <- read_parquet("analysis/cache/master_species.parquet") |> as_tibble()
pca_songs <- read_parquet("analysis/cache/pca_audio_songs.parquet") |> as_tibble()
pca_calls <- read_parquet("analysis/cache/pca_audio_calls.parquet") |> as_tibble()
ct_tree <- readRDS("analysis/cache/cladetree_pruned.rds")

SC_COLORS <- c("Songs" = "#1f78b4", "Calls" = "#d95f02")
form_rhs <- "z_morph_pc1 + z_morph_pc2 + z_morph_pc3 + z_hab_open + z_migration + lifestyle"

prep_avonet_layer <- function(pca_layer, layer_label) {
  df <- pca_layer |>
    left_join(master, by = "species_idx") |>
    filter(
      in_cladetree,
      !is.na(Mass), Mass > 0,
      !is.na(Beak_Length_Culmen), Beak_Length_Culmen > 0,
      !is.na(Beak_Width), Beak_Width > 0,
      !is.na(Beak_Depth), Beak_Depth > 0,
      !is.na(Habitat_Density),
      !is.na(Primary_Lifestyle),
      !is.na(Migration),
      !is.na(suppressWarnings(as.numeric(Migration)))
    ) |>
    mutate(
      log_mass = log10(Mass),
      log_blen = log10(Beak_Length_Culmen),
      log_bwid = log10(Beak_Width),
      log_bdep = log10(Beak_Depth)
    )

  # Orthogonal Morphological PCA on [log_mass, log_blen, log_bwid, log_bdep] (no residualization)
  m_pca <- prcomp(df[, c("log_mass", "log_blen", "log_bwid", "log_bdep")], center = TRUE, scale. = TRUE)
  s1 <- if (m_pca$rotation["log_mass", 1] < 0) -1 else 1
  s2 <- if (m_pca$rotation["log_blen", 2] < 0) -1 else 1
  s3 <- if (m_pca$rotation["log_bwid", 3] < 0) -1 else 1
  scores <- m_pca$x
  scores[, 1] <- scores[, 1] * s1
  scores[, 2] <- scores[, 2] * s2
  scores[, 3] <- scores[, 3] * s3
  var_exp <- round(100 * (m_pca$sdev^2 / sum(m_pca$sdev^2)), 2)

  cat(sprintf("[%s] Complete AVONET + CladeTree dataset: n = %d species\n", layer_label, nrow(df)))
  cat(sprintf("[%s] Morph PCA variance explained: PC1=%.2f%%, PC2=%.2f%%, PC3=%.2f%%, PC4=%.2f%%\n",
              layer_label, var_exp[1], var_exp[2], var_exp[3], var_exp[4]))
  rot <- m_pca$rotation
  rot[, 1] <- rot[, 1] * s1; rot[, 2] <- rot[, 2] * s2; rot[, 3] <- rot[, 3] * s3
  print(round(rot[, 1:3], 3))

  df <- df |>
    mutate(
      z_morph_pc1 = as.numeric(scale(scores[, 1])),
      z_morph_pc2 = as.numeric(scale(scores[, 2])),
      z_morph_pc3 = as.numeric(scale(scores[, 3])),
      z_log_mass  = as.numeric(scale(log_mass)),
      z_hab_open  = as.numeric(scale(as.numeric(Habitat_Density))),
      z_migration = as.numeric(scale(as.numeric(Migration))),
      lifestyle   = factor(Primary_Lifestyle, levels = c("Insessorial", "Terrestrial", "Aerial", "Aquatic", "Generalist"))
    )
  df
}

run_pgls_layer <- function(df, layer_label) {
  tr <- keep.tip(ct_tree, df$tip_clements)
  df_ct <- as.data.frame(df)
  rownames(df_ct) <- df_ct$tip_clements
  df_ct <- df_ct[tr$tip.label, , drop = FALSE]

  r2_rows <- list()
  coef_rows <- list()

  for (k in 1:5) {
    pc <- paste0("PC", k)
    f_full <- as.formula(paste0(pc, " ~ ", form_rhs))

    fit_ols  <- lm(f_full, data = df_ct)
    s_ols    <- summary(fit_ols)
    fit_pgls <- phylolm(f_full, data = df_ct, phy = tr, model = "lambda")
    s_pgls   <- summary(fit_pgls)

    r2_size <- phylolm(as.formula(paste0(pc, " ~ z_morph_pc1")), data = df_ct, phy = tr, model = "lambda")$r.squared
    r2_beak <- phylolm(as.formula(paste0(pc, " ~ z_morph_pc2 + z_morph_pc3")), data = df_ct, phy = tr, model = "lambda")$r.squared
    r2_hab  <- phylolm(as.formula(paste0(pc, " ~ z_hab_open")), data = df_ct, phy = tr, model = "lambda")$r.squared
    r2_life <- phylolm(as.formula(paste0(pc, " ~ lifestyle + z_migration")), data = df_ct, phy = tr, model = "lambda")$r.squared

    r2_rows[[k]] <- tibble(
      layer = layer_label,
      pc = pc,
      n = nrow(df_ct),
      ols_r2 = round(s_ols$r.squared, 4),
      pgls_r2 = round(fit_pgls$r.squared, 4),
      pgls_cor2 = round(cor(df_ct[[pc]], fitted(fit_pgls))^2, 4),
      resid_lambda = round(fit_pgls$optpar, 4),
      pgls_r2_morph_pc1 = round(r2_size, 4),
      pgls_r2_morph_pc23 = round(r2_beak, 4),
      pgls_r2_hab  = round(r2_hab, 4),
      pgls_r2_life = round(r2_life, 4)
    )

    if (k <= 2) {
      ctab <- as.data.frame(s_pgls$coefficients) |>
        tibble::rownames_to_column("term") |>
        as_tibble() |>
        rename(estimate = Estimate, std_error = StdErr, t_value = t.value, p_value = p.value) |>
        mutate(layer = layer_label, pc = pc, n = nrow(df_ct), model = "PGLS_CladeTree")

      otab <- as.data.frame(s_ols$coefficients) |>
        tibble::rownames_to_column("term") |>
        as_tibble() |>
        rename(estimate = Estimate, std_error = `Std. Error`, t_value = `t value`, p_value = `Pr(>|t|)`) |>
        mutate(layer = layer_label, pc = pc, n = nrow(df_ct), model = "OLS")

      coef_rows[[k]] <- bind_rows(ctab, otab) |> relocate(layer, pc, model, n, term)
    }

    cat(sprintf("  [%s %-3s] OLS R2=%.4f -> PGLS R2=%.4f (lambda=%.3f) | MorphPC1=%.4f | MorphPC23=%.4f | Hab=%.4f | Life=%.4f\n",
                layer_label, pc, s_ols$r.squared, fit_pgls$r.squared, fit_pgls$optpar, r2_size, r2_beak, r2_hab, r2_life))
  }

  list(r2 = bind_rows(r2_rows), coefs = bind_rows(coef_rows))
}

run_trait_mantel <- function(df, layer_label, cos_file) {
  cos_df <- read_parquet(cos_file)
  sidx <- cos_df$species_idx
  cos_mat <- as.matrix(cos_df[, -1])

  sub_m <- df |> filter(species_idx %in% sidx)
  keep_pos <- match(sub_m$species_idx, sidx)
  cos_mat <- cos_mat[keep_pos, keep_pos]

  tr_sub <- keep.tip(ct_tree, sub_m$tip_clements)
  ord <- match(tr_sub$tip.label, sub_m$tip_clements)
  sub_m <- sub_m[ord, ]
  cos_mat <- cos_mat[ord, ord]
  pat_mat <- cophenetic.phylo(tr_sub)[tr_sub$tip.label, tr_sub$tip.label]

  d_aud  <- as.dist(cos_mat)
  d_phy  <- as.dist(pat_mat)
  d_mass <- dist(sub_m$z_morph_pc1)
  d_beak <- dist(cbind(sub_m$z_morph_pc2, sub_m$z_morph_pc3))
  d_hab  <- dist(sub_m$z_hab_open)

  rm_mass <- mantel(d_aud, d_mass, permutations = 499)
  rm_beak <- mantel(d_aud, d_beak, permutations = 499)
  rm_hab  <- mantel(d_aud, d_hab,  permutations = 499)

  pm_mass <- mantel.partial(d_aud, d_mass, d_phy, permutations = 499)
  pm_beak <- mantel.partial(d_aud, d_beak, d_phy, permutations = 499)
  pm_hab  <- mantel.partial(d_aud, d_hab,  d_phy, permutations = 499)

  tibble(
    layer = layer_label,
    trait_block = c("Morph PC1 (Body+Beak Size)", "Morph PC2-PC3 (Beak Shape)", "Habitat Density (AAH)"),
    n_species = nrow(sub_m),
    raw_mantel_r = round(c(rm_mass$statistic, rm_beak$statistic, rm_hab$statistic), 4),
    raw_mantel_p = c(rm_mass$signif, rm_beak$signif, rm_hab$signif),
    partial_mantel_r_given_phylo = round(c(pm_mass$statistic, pm_beak$statistic, pm_hab$statistic), 4),
    partial_mantel_p = c(pm_mass$signif, pm_beak$signif, pm_hab$signif)
  )
}

df_s <- prep_avonet_layer(pca_songs, "Songs")
df_c <- prep_avonet_layer(pca_calls, "Calls")

cat("\n--- OLS vs. PGLS (PC1-PC5) ---\n")
res_s <- run_pgls_layer(df_s, "Songs")
res_c <- run_pgls_layer(df_c, "Calls")

r2_sc   <- bind_rows(res_s$r2, res_c$r2)
coef_sc <- bind_rows(res_s$coefs, res_c$coefs)
write_csv(r2_sc,   "analysis/tables/session5_ols_vs_pgls_r2_sc.csv")
write_csv(coef_sc, "analysis/tables/session5_pgls_coefficients_sc.csv")

cat("\n--- 1,536-D Trait Partial Mantel (Controlling for Phylogeny) ---\n")
pm_sc <- bind_rows(
  run_trait_mantel(df_s, "Songs", "analysis/cache/sc_cosdist_global_cladetree_song.parquet"),
  run_trait_mantel(df_c, "Calls", "analysis/cache/sc_cosdist_global_cladetree_call.parquet")
)
write_csv(pm_sc, "analysis/tables/session5_1536d_trait_partial_mantel_sc.csv")
print(pm_sc, width = 140)

# ==============================================================================
# Figure 5_sc: OLS vs PGLS R^2 on PC1-PC5 & PC1/PC2 PGLS t-stats (Songs vs Calls)
# ==============================================================================
r2_long <- r2_sc |>
  select(layer, pc, OLS = ols_r2, PGLS = pgls_r2) |>
  pivot_longer(cols = c(OLS, PGLS), names_to = "model", values_to = "r2") |>
  mutate(
    pc = factor(pc, levels = paste0("PC", 1:5)),
    layer = factor(layer, levels = c("Songs", "Calls")),
    model = factor(model, levels = c("OLS", "PGLS"))
  )

p_r2 <- ggplot(r2_long, aes(x = pc, y = r2, fill = model)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.64, alpha = 0.92) +
  geom_text(aes(label = sprintf("%.1f%%", 100 * r2)),
            position = position_dodge(width = 0.72), vjust = -0.35, size = 2.6, fontface = "bold") +
  facet_wrap(~ layer, ncol = 1) +
  scale_fill_manual(values = c("OLS" = "#a6cee3", "PGLS" = "#1f78b4")) +
  scale_y_continuous(labels = percent_format(accuracy = 1), expand = expansion(mult = c(0, 0.18))) +
  labs(
    title = "A. Apparent (OLS) vs. Phylogeny-Controlled (PGLS) R²",
    subtitle = "Top-5 layer-specific Perch 2.0 PCs (CladeTree Pagel's lambda)",
    x = "Acoustic Principal Component", y = "Variance Explained (R²)", fill = NULL
  ) +
  theme_atlas() +
  theme(legend.position = "top")

t_plot <- coef_sc |>
  filter(model == "PGLS_CladeTree",
         term %in% c("z_morph_pc1", "z_morph_pc2", "z_morph_pc3", "z_hab_open", "z_migration")) |>
  mutate(
    term_label = recode(
      term,
      z_morph_pc1 = "Morph PC1 (Size)",
      z_morph_pc2 = "Morph PC2 (Beak Shape)",
      z_morph_pc3 = "Morph PC3 (Beak Bulk)",
      z_hab_open  = "Habitat Openness (AAH)",
      z_migration = "Migration"
    ),
    layer_pc = factor(paste(layer, pc), levels = c("Songs PC1", "Songs PC2", "Calls PC1", "Calls PC2")),
    stars = ifelse(p_value < 0.001, "***", ifelse(p_value < 0.01, "**", ifelse(p_value < 0.05, "*", "")))
  )

p_t <- ggplot(t_plot, aes(x = layer_pc, y = term_label, fill = abs(t_value))) +
  geom_tile(color = "white", linewidth = 0.9) +
  geom_text(aes(label = sprintf("t=%.1f\n%s", t_value, stars)),
            size = 3.0, fontface = "bold", color = "white") +
  scale_fill_gradient(low = "#6baed6", high = "#08306b", name = "|t-stat|") +
  labs(
    title = "B. Independent Evolutionary Effects (PGLS t-stats)",
    subtitle = "PC1 & PC2 separately for Songs-only and Calls-only",
    x = NULL, y = NULL
  ) +
  theme_atlas()

p5_sc <- p_r2 + p_t +
  plot_layout(widths = c(1.15, 1.0)) +
  plot_annotation(
    title = "AVONET Allometry, Beak Mechanics & Habitat Adaptation: Songs-Only vs. Calls-Only (RQ4)",
    caption = "Source: Atlas of Birdsong v4 + AVONET (Tobias et al. 2022) + CladeTree (McTavish et al. 2025). *** p<0.001, ** p<0.01, * p<0.05."
  )

ggsave("analysis/figures/fig05_ols_vs_pgls_r2_sc.svg", p5_sc, width = 12.2, height = 6.2, device = grDevices::svg)

cat("\nSession 5 (Songs vs. Calls) complete!\n")
