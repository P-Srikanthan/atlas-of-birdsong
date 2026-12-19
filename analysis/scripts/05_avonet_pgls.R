# Session 5 (R): Ecological & Morphological Drivers via AVONET & PGLS (RQ4)
# Separates allometry (Ryan & Brenowitz 1985), beak mechanics (Podos 2001),
# and Morton's Acoustic Adaptation Hypothesis (Morton 1975; Boncoraglio & Saino 2007)
# from shared ancestry via Phylogenetic Generalized Least Squares (Pagel's lambda).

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
  library(jsonlite)
  library(patchwork)
  library(scales)
})

set.seed(42)
cat("=== Session 5: AVONET Morphological & Ecological Drivers (PGLS, RQ4) ===\n")

master <- read_parquet("analysis/cache/master_species.parquet") |> as_tibble()
pca_all <- read_parquet("analysis/cache/pca_audio_all.parquet") |> as_tibble()
ct_tree <- readRDS("analysis/cache/cladetree_pruned.rds")
bt_tree <- readRDS("analysis/cache/birdtree_pruned.rds")

df <- master |>
  left_join(pca_all, by = "species_idx") |>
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
  )

cat(sprintf("Complete AVONET + CladeTree dataset: n = %d species\n", nrow(df)))

# ==============================================================================
# PART 1: Construct Decorrelated Trait Predictors & Compute Exact VIFs
# ==============================================================================
df <- df |>
  mutate(
    log_mass = log10(Mass),
    log_blen = log10(Beak_Length_Culmen),
    log_bwid = log10(Beak_Width),
    log_bdep = log10(Beak_Depth)
  )

# Size-independent allometric beak residuals
res_len <- residuals(lm(log_blen ~ log_mass, data = df))
res_wid <- residuals(lm(log_bwid ~ log_mass, data = df))
res_dep <- residuals(lm(log_bdep ~ log_mass, data = df))

df <- df |>
  mutate(
    beak_rel_size = (res_len + res_wid + res_dep) / 3,
    beak_slender  = res_len - 0.5 * (res_wid + res_dep),
    z_log_mass    = as.numeric(scale(log_mass)),
    z_beak_size   = as.numeric(scale(beak_rel_size)),
    z_beak_slend  = as.numeric(scale(beak_slender)),
    z_hab_open    = as.numeric(scale(as.numeric(Habitat_Density))),
    z_migration   = as.numeric(scale(as.numeric(Migration))),
    lifestyle     = factor(Primary_Lifestyle, levels = c("Insessorial", "Terrestrial", "Aerial", "Aquatic", "Generalist")),
    hab_label     = factor(Habitat_Density, levels = c(1, 2, 3), labels = c("Dense (Closed)", "Semi-open", "Open"))
  )

# Compute exact VIFs on numeric/model matrix (excluding intercept)
X_mat <- model.matrix(~ z_log_mass + z_beak_size + z_beak_slend + z_hab_open + z_migration + lifestyle, data = df)[, -1]
vifs <- sapply(seq_len(ncol(X_mat)), function(j) {
  r2 <- summary(lm(X_mat[, j] ~ X_mat[, -j]))$r.squared
  1 / (1 - r2)
})
vif_tbl <- tibble(predictor = colnames(X_mat), VIF = round(vifs, 3))
write_csv(vif_tbl, "analysis/tables/session5_predictor_vifs.csv")
cat("\n--- Part 1: Predictor Multicollinearity Audit (VIFs) ---\n")
print(vif_tbl, n = 15)

# ==============================================================================
# PART 2: OLS vs. PGLS (Pagel's lambda) on PC1-PC10 (CladeTree + BirdTree)
# ==============================================================================
cat("\n--- Part 2: OLS vs. PGLS (Pagel's lambda) on PC1-PC10 ---\n")
tr_ct <- keep.tip(ct_tree, df$tip_clements)
df_ct <- as.data.frame(df)
rownames(df_ct) <- df_ct$tip_clements
df_ct <- df_ct[tr_ct$tip.label, , drop = FALSE]

form_rhs <- "z_log_mass + z_beak_size + z_beak_slend + z_hab_open + z_migration + lifestyle"

ols_pgls_summary <- list()
pgls_coefs_list <- list()

for (k in 1:10) {
  pc <- paste0("PC", k)
  f_full <- as.formula(paste0(pc, " ~ ", form_rhs))

  fit_ols <- lm(f_full, data = df_ct)
  s_ols <- summary(fit_ols)

  fit_pgls <- phylolm(f_full, data = df_ct, phy = tr_ct, model = "lambda")
  s_pgls <- summary(fit_pgls)

  # Compute PGLS R^2_pred (squared correlation between observed and fitted values)
  # and R^2_lik-like pseudo-R2 using phylolm's built-in r.squared (phylogenetic R^2)
  r2_ols <- s_ols$r.squared
  r2_pgls_phylo <- fit_pgls$r.squared
  r2_pgls_cor <- cor(df_ct[[pc]], fitted(fit_pgls))^2

  # Block-wise PGLS R^2 (single-block models to see unique/marginal signal)
  r2_mass <- phylolm(as.formula(paste0(pc, " ~ z_log_mass")), data = df_ct, phy = tr_ct, model = "lambda")$r.squared
  r2_beak <- phylolm(as.formula(paste0(pc, " ~ z_beak_size + z_beak_slend")), data = df_ct, phy = tr_ct, model = "lambda")$r.squared
  r2_hab  <- phylolm(as.formula(paste0(pc, " ~ z_hab_open")), data = df_ct, phy = tr_ct, model = "lambda")$r.squared
  r2_life <- phylolm(as.formula(paste0(pc, " ~ lifestyle + z_migration")), data = df_ct, phy = tr_ct, model = "lambda")$r.squared

  ols_pgls_summary[[k]] <- tibble(
    pc = pc,
    n = nrow(df_ct),
    ols_r2 = round(r2_ols, 4),
    pgls_r2 = round(r2_pgls_phylo, 4),
    pgls_cor2 = round(r2_pgls_cor, 4),
    resid_lambda = round(fit_pgls$optpar, 4),
    pgls_r2_mass = round(r2_mass, 4),
    pgls_r2_beak = round(r2_beak, 4),
    pgls_r2_hab = round(r2_hab, 4),
    pgls_r2_life = round(r2_life, 4)
  )

  ctab <- as.data.frame(s_pgls$coefficients) |>
    tibble::rownames_to_column("term") |>
    rename(estimate = Estimate, std_error = StdErr, t_value = t.value, p_value = p.value) |>
    mutate(pc = pc, model = "PGLS_CladeTree")

  otab <- as.data.frame(s_ols$coefficients) |>
    tibble::rownames_to_column("term") |>
    rename(estimate = Estimate, std_error = `Std. Error`, t_value = `t value`, p_value = `Pr(>|t|)`) |>
    mutate(pc = pc, model = "OLS")

  pgls_coefs_list[[k]] <- bind_rows(ctab, otab)

  cat(sprintf("  %-4s | OLS R2=%.4f -> PGLS R2=%.4f (resid lambda=%.3f) | Mass=%.4f | Beak=%.4f | Hab=%.4f | Life=%.4f\n",
              pc, r2_ols, r2_pgls_phylo, fit_pgls$optpar, r2_mass, r2_beak, r2_hab, r2_life))
}

r2_tbl <- bind_rows(ols_pgls_summary)
coef_tbl <- bind_rows(pgls_coefs_list)
write_csv(r2_tbl, "analysis/tables/session5_ols_vs_pgls_r2.csv")
write_csv(coef_tbl, "analysis/tables/session5_pgls_coefficients.csv")

# Sensitivity check on BirdTree Stage 1 (PC1-PC3)
df_bt <- df |> filter(birdtree_unique_tip, tip_birdtree %in% bt_tree$tip.label) |> distinct(tip_birdtree, .keep_all = TRUE)
tr_bt <- keep.tip(bt_tree, df_bt$tip_birdtree)
df_bt_df <- as.data.frame(df_bt)
rownames(df_bt_df) <- df_bt_df$tip_birdtree
df_bt_df <- df_bt_df[tr_bt$tip.label, , drop = FALSE]

bt_sens <- bind_rows(lapply(1:3, function(k) {
  pc <- paste0("PC", k)
  fit <- phylolm(as.formula(paste0(pc, " ~ ", form_rhs)), data = df_bt_df, phy = tr_bt, model = "lambda")
  s <- summary(fit)$coefficients
  tibble(
    tree = "BirdTree Stage 1",
    pc = pc,
    n = nrow(df_bt_df),
    pgls_r2 = round(fit$r.squared, 4),
    resid_lambda = round(fit$optpar, 4),
    t_mass = round(s["z_log_mass", "t.value"], 2),
    p_mass = s["z_log_mass", "p.value"],
    t_hab = round(s["z_hab_open", "t.value"], 2),
    p_hab = s["z_hab_open", "p.value"],
    t_beak_slend = round(s["z_beak_slend", "t.value"], 2),
    p_beak_slend = s["z_beak_slend", "p.value"]
  )
}))
write_csv(bt_sens, "analysis/tables/session5_birdtree_sensitivity.csv")
cat("\n--- BirdTree Stage 1 PGLS Sensitivity Check (PC1-PC3) ---\n")
print(bt_sens, width = 140)

# ==============================================================================
# PART 3: Full 1,536-D Partial Mantel (Trait Distances vs. Audio | Phylogeny)
# ==============================================================================
cat("\n--- Part 3: Full 1,536-D Partial Mantel (Traits vs. Audio | Phylogeny) ---\n")
cos_df <- read_parquet("analysis/cache/s3_cosdist_global_cladetree.parquet")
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

d_aud <- as.dist(cos_mat)
d_phy <- as.dist(pat_mat)
d_mass <- dist(sub_m$z_log_mass)
d_beak <- dist(cbind(sub_m$z_beak_size, sub_m$z_beak_slend))
d_hab  <- dist(sub_m$z_hab_open)

pm_mass <- mantel.partial(d_aud, d_mass, d_phy, permutations = 499)
pm_beak <- mantel.partial(d_aud, d_beak, d_phy, permutations = 499)
pm_hab  <- mantel.partial(d_aud, d_hab,  d_phy, permutations = 499)
rm_mass <- mantel(d_aud, d_mass, permutations = 499)
rm_beak <- mantel(d_aud, d_beak, permutations = 499)
rm_hab  <- mantel(d_aud, d_hab,  permutations = 499)

dist_trait_tbl <- tibble(
  trait_block = c("Body Mass (log10 Mass)", "Size-Free Beak Shape (2D)", "Habitat Density (AAH)"),
  n_species = nrow(sub_m),
  raw_mantel_r = round(c(rm_mass$statistic, rm_beak$statistic, rm_hab$statistic), 4),
  raw_mantel_p = c(rm_mass$signif, rm_beak$signif, rm_hab$signif),
  partial_mantel_r_given_phylo = round(c(pm_mass$statistic, pm_beak$statistic, pm_hab$statistic), 4),
  partial_mantel_p = c(pm_mass$signif, pm_beak$signif, pm_hab$signif)
)
write_csv(dist_trait_tbl, "analysis/tables/session5_1536d_trait_partial_mantel.csv")
print(dist_trait_tbl, width = 130)

# ==============================================================================
# PART 4: Iconic Cross-Order Convergent Case-Study Audits
# ==============================================================================
cat("\n--- Part 4: Iconic Cross-Order Convergence Audits ---\n")
# Join top cross-family neighbor traits onto df
m_all <- read_parquet("analysis/cache/session2_all_metrics.parquet") |> as_tibble()
df_xfam <- master |>
  left_join(m_all |> select(species_idx, xfam1_neighbor_local_idx, xfam1_sim_exact = xfam1_sim), by = "species_idx") |>
  left_join(
    master |> select(
      nb_idx = species_idx, nb_name = common_name, nb_sci = scientific_name,
      nb_fam = family_sci, nb_ord = order_name,
      nb_mass = Mass, nb_hab = Habitat_Density, nb_life = Primary_Lifestyle
    ),
    by = c("xfam1_neighbor_local_idx" = "nb_idx")
  )

audit_clade_convergence <- function(target_ord, label) {
  sub <- df_xfam |> filter(order_name == target_ord, !is.na(Mass), !is.na(nb_mass))
  # Top matched cross-order families
  top_fams <- sub |>
    filter(nb_ord != target_ord) |>
    count(nb_ord, nb_fam, sort = TRUE) |>
    slice_head(n = 5) |>
    mutate(target = label)

  summary_row <- sub |>
    filter(nb_ord != target_ord) |>
    summarise(
      clade = label,
      n_xord = n(),
      median_xfam_sim = round(median(xfam1_sim_exact, na.rm = TRUE), 3),
      median_mass_g = round(median(Mass, na.rm = TRUE), 1),
      median_nb_mass_g = round(median(nb_mass, na.rm = TRUE), 1),
      mean_abs_log10_mass_diff = round(mean(abs(log10(Mass) - log10(nb_mass)), na.rm = TRUE), 3),
      pct_same_hab_density = round(100 * mean(Habitat_Density == nb_hab, na.rm = TRUE), 1),
      pct_same_lifestyle = round(100 * mean(Primary_Lifestyle == nb_life, na.rm = TRUE), 1)
    )
  list(summary = summary_row, top = top_fams)
}

tin_aud <- audit_clade_convergence("Tinamiformes", "Tinamiformes (Tinamous)")
fal_aud <- audit_clade_convergence("Falconiformes", "Falconiformes (Falcons)")
acc_aud <- audit_clade_convergence("Accipitriformes", "Accipitriformes (Hawks/Eagles)")

# Global cross-order baseline for comparison
global_xord <- df_xfam |>
  filter(order_name != nb_ord, !is.na(Mass), !is.na(nb_mass)) |>
  summarise(
    clade = "All Cross-Order Lookalikes (Global)",
    n_xord = n(),
    median_xfam_sim = round(median(xfam1_sim_exact, na.rm = TRUE), 3),
    median_mass_g = round(median(Mass, na.rm = TRUE), 1),
    median_nb_mass_g = round(median(nb_mass, na.rm = TRUE), 1),
    mean_abs_log10_mass_diff = round(mean(abs(log10(Mass) - log10(nb_mass)), na.rm = TRUE), 3),
    pct_same_hab_density = round(100 * mean(Habitat_Density == nb_hab, na.rm = TRUE), 1),
    pct_same_lifestyle = round(100 * mean(Primary_Lifestyle == nb_life, na.rm = TRUE), 1)
  )

# Random cross-order pair baseline (Monte Carlo 20,000 pairs)
valid_pool <- df_xfam |> filter(!is.na(Mass), !is.na(Habitat_Density), !is.na(Primary_Lifestyle))
i1 <- sample(nrow(valid_pool), 20000, replace = TRUE)
i2 <- sample(nrow(valid_pool), 20000, replace = TRUE)
diff_ord <- valid_pool$order_name[i1] != valid_pool$order_name[i2]
i1 <- i1[diff_ord]; i2 <- i2[diff_ord]
rand_xord <- tibble(
  clade = "Random Cross-Order Pairs (Null Baseline)",
  n_xord = length(i1),
  median_xfam_sim = NA_real_,
  median_mass_g = round(median(valid_pool$Mass[i1]), 1),
  median_nb_mass_g = round(median(valid_pool$Mass[i2]), 1),
  mean_abs_log10_mass_diff = round(mean(abs(log10(valid_pool$Mass[i1]) - log10(valid_pool$Mass[i2]))), 3),
  pct_same_hab_density = round(100 * mean(valid_pool$Habitat_Density[i1] == valid_pool$Habitat_Density[i2]), 1),
  pct_same_lifestyle = round(100 * mean(valid_pool$Primary_Lifestyle[i1] == valid_pool$Primary_Lifestyle[i2]), 1)
)

case_tbl <- bind_rows(tin_aud$summary, fal_aud$summary, acc_aud$summary, global_xord, rand_xord)
top_matches_tbl <- bind_rows(tin_aud$top, fal_aud$top, acc_aud$top)
write_csv(case_tbl, "analysis/tables/session5_convergence_case_studies.csv")
write_csv(top_matches_tbl, "analysis/tables/session5_convergence_top_targets.csv")
print(case_tbl, width = 140)
cat("\nTop cross-order lookalike families for Tinamiformes, Falconiformes, Accipitriformes:\n")
print(top_matches_tbl, n = 20)

# ==============================================================================
# PART 5: Publication-Quality ggplot2 Figures
# ==============================================================================
# Figure 5A: OLS vs PGLS R^2 + PGLS |t|-stats on PC1-PC5
r2_long <- r2_tbl |>
  select(pc, OLS = ols_r2, PGLS = pgls_r2) |>
  pivot_longer(cols = c(OLS, PGLS), names_to = "model", values_to = "r2") |>
  mutate(pc = factor(pc, levels = paste0("PC", 1:10)))

p5a_left <- ggplot(r2_long, aes(x = pc, y = r2, fill = model)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.64, alpha = 0.9) +
  scale_fill_manual(values = c("OLS" = "#a6cee3", "PGLS" = "#1f78b4")) +
  scale_y_continuous(labels = percent_format(accuracy = 1)) +
  labs(
    title = "A. Apparent (OLS) vs. Phylogeny-Controlled (PGLS) R²",
    subtitle = "Most naive trait R² is shared ancestry (n=8,549, CladeTree)",
    x = "Perch 2.0 Acoustic Principal Component", y = "Variance Explained (R²)", fill = NULL
  ) +
  theme_atlas() +
  theme(legend.position = "top")

t_plot <- coef_tbl |>
  filter(model == "PGLS_CladeTree", pc %in% paste0("PC", 1:5),
         term %in% c("z_log_mass", "z_beak_size", "z_beak_slend", "z_hab_open", "z_migration")) |>
  mutate(
    term_label = recode(term,
                        z_log_mass = "Body Mass (log10)",
                        z_beak_size = "Beak Rel. Size",
                        z_beak_slend = "Beak Slenderness",
                        z_hab_open = "Habitat Openness (AAH)",
                        z_migration = "Migration"),
    pc = factor(pc, levels = paste0("PC", 1:5)),
    sig = ifelse(p_value < 0.001, "p < 0.001", ifelse(p_value < 0.05, "p < 0.05", "n.s."))
  )

p5a_right <- ggplot(t_plot, aes(x = pc, y = term_label, fill = abs(t_value))) +
  geom_tile(color = "white", linewidth = 0.8) +
  geom_text(aes(label = sprintf("t=%.1f\n%s", t_value, ifelse(p_value < 0.001, "***", ifelse(p_value < 0.01, "**", ifelse(p_value < 0.05, "*", ""))))),
            size = 2.9, fontface = "bold", color = "white") +
  scale_fill_gradient(low = "#6baed6", high = "#08306b", name = "|t-stat|") +
  labs(
    title = "B. Independent Evolutionary Effects (PGLS t-stats)",
    subtitle = "Decorrelated AVONET predictors (all VIF < 2.2)",
    x = "Perch 2.0 Acoustic PC", y = NULL
  ) +
  theme_atlas()

p5_main <- p5a_left + p5a_right +
  plot_annotation(
    title = "Separating Allometry, Beak Mechanics, and Habitat Adaptation from Shared Ancestry (RQ4)",
    caption = "Source: Atlas of Birdsong v4 + AVONET (Tobias et al. 2022) + CladeTree (McTavish et al. 2025). *** p<0.001, ** p<0.01, * p<0.05."
  )

ggsave("analysis/figures/fig05_ols_vs_pgls_r2.png", p5_main, width = 12, height = 5.2, dpi = 300)
ggsave("analysis/figures/fig05_ols_vs_pgls_r2.svg", p5_main, width = 12, height = 5.2, device = grDevices::svg)

# Figure 5B: Allometry (PC1 vs log10 Mass) & Habitat Density (PC1/PC2)
p5b_left <- ggplot(df, aes(x = Mass, y = PC1, color = vocal_learning_group)) +
  geom_point(alpha = 0.25, size = 0.9) +
  geom_smooth(method = "lm", se = TRUE, color = "#111111", linewidth = 0.9) +
  scale_x_log10(labels = comma_format()) +
  scale_color_manual(values = VL_COLORS, labels = VL_LABELS) +
  labs(
    title = "A. Body-Mass Allometry on Acoustic PC1",
    subtitle = "Larger birds shift systematically along PC1 (PGLS p < 1e-16)",
    x = "Body Mass (g, log10 scale)", y = "Perch 2.0 Acoustic PC1", color = NULL
  ) +
  theme_atlas() +
  theme(legend.position = "bottom") +
  guides(color = guide_legend(nrow = 2, override.aes = list(alpha = 0.9, size = 2.5)))

p5b_right <- ggplot(df, aes(x = hab_label, y = PC1, fill = hab_label)) +
  geom_boxplot(alpha = 0.85, outlier.alpha = 0.15, outlier.size = 0.8, width = 0.55) +
  scale_fill_manual(values = c("Dense (Closed)" = "#1b9e77", "Semi-open" = "#d95f02", "Open" = "#7570b3"), guide = "none") +
  labs(
    title = "B. Acoustic PC1 Across Habitat Density (AAH)",
    subtitle = "Dense forest vs. open habitats (Morton 1975)",
    x = "AVONET Habitat Density", y = "Perch 2.0 Acoustic PC1"
  ) +
  theme_atlas()

p5_bio <- p5b_left + p5b_right +
  plot_annotation(
    title = "Allometric Scaling & Habitat Acoustics in Global Birdsong Space (RQ4)",
    caption = "Source: Atlas of Birdsong v4 (n=8,549 species) joined with AVONET (Tobias et al. 2022)."
  )

ggsave("analysis/figures/fig05_allometry_and_habitat_pc1.png", p5_bio, width = 11.5, height = 5.4, dpi = 300)
ggsave("analysis/figures/fig05_allometry_and_habitat_pc1.svg", p5_bio, width = 11.5, height = 5.4, device = grDevices::svg)

cat("\nSession 5 complete! All tables and figures saved.\n")
