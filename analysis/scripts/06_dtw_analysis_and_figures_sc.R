# Session 6 Step 4 (_sc, R): Statistical Comparison & Publication Figure for
# Songs-Only vs. Calls-Only Mel-Spectrogram DTW Audit (RQ5)

source("analysis/scripts/_common.R")

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(readr)
  library(ggplot2)
  library(patchwork)
  library(scales)
})

cat("=== Session 6 Step 4 (_sc): R Statistical Audit of Mel-Spectrogram DTW (Songs vs. Calls) ===\n")

dtw <- read_csv("analysis/tables/session6_dtw_pair_results_sc.csv", show_col_types = FALSE)

type_levels <- c(
  "Sister-Species (Same-Genus)",
  "Sympatric Cross-Family",
  "Allopatric Cross-Family",
  "Random Unrelated Pairs (Null)"
)

short_labels <- c(
  "Sister-Species (Same-Genus)"   = "Sister-Species\n(Same-Genus)",
  "Sympatric Cross-Family"        = "Sympatric\nCross-Family",
  "Allopatric Cross-Family"       = "Allopatric\nCross-Family",
  "Random Unrelated Pairs (Null)" = "Random Null\n(Cross-Family)"
)

dtw <- dtw |>
  mutate(
    layer = factor(layer, levels = c("Songs", "Calls")),
    layer_label = factor(
      ifelse(layer == "Songs", "Songs-Only", "Calls-Only"),
      levels = c("Songs-Only", "Calls-Only")
    ),
    pair_type = factor(pair_type, levels = type_levels)
  )

# 1. Summary Table
summary_tbl <- dtw |>
  group_by(layer, pair_type) |>
  summarise(
    n_pairs = n(),
    median_perch_cos = round(median(perch_cosine, na.rm = TRUE), 4),
    median_timbre_dist = round(median(timbre_cosine_dist), 4),
    median_centroid_diff_hz = round(median(centroid_diff_hz), 1),
    median_peak_freq_diff_hz = round(median(peak_freq_diff_hz), 1),
    median_dtw_ordered = round(median(dtw_ordered_dist), 4),
    median_dtw_shuffled = round(median(dtw_shuffled_dist), 4),
    median_syntax_gain = round(median(syntax_gain), 5),
    pct_positive_syntax_gain = round(100 * mean(syntax_gain > 0), 1),
    .groups = "drop"
  )

write_csv(summary_tbl, "analysis/tables/session6_dtw_summary_sc.csv")
cat("\n--- Summary Table (Songs-Only vs. Calls-Only) ---\n")
print(summary_tbl, n = 20, width = 160)

# 2. Pairwise Wilcoxon Tests per Layer
run_wtest <- function(df_sub, layer_name, g1, g2, col) {
  x1 <- df_sub[[col]][df_sub$pair_type == g1]
  x2 <- df_sub[[col]][df_sub$pair_type == g2]
  wt <- wilcox.test(x1, x2)
  tibble(
    layer = layer_name,
    comparison = paste(g1, "vs", g2),
    metric = col,
    med1 = round(median(x1), 5),
    med2 = round(median(x2), 5),
    p_value = wt$p.value
  )
}

run_layer_tests <- function(layer_name) {
  sub <- dtw |> filter(layer == layer_name)
  bind_rows(
    run_wtest(sub, layer_name, "Allopatric Cross-Family", "Random Unrelated Pairs (Null)", "timbre_cosine_dist"),
    run_wtest(sub, layer_name, "Sympatric Cross-Family",  "Random Unrelated Pairs (Null)", "timbre_cosine_dist"),
    run_wtest(sub, layer_name, "Allopatric Cross-Family", "Random Unrelated Pairs (Null)", "dtw_ordered_dist"),
    run_wtest(sub, layer_name, "Sympatric Cross-Family",  "Allopatric Cross-Family",       "dtw_ordered_dist"),
    run_wtest(sub, layer_name, "Sister-Species (Same-Genus)", "Allopatric Cross-Family",   "dtw_ordered_dist"),
    run_wtest(sub, layer_name, "Sister-Species (Same-Genus)", "Allopatric Cross-Family",   "syntax_gain"),
    run_wtest(sub, layer_name, "Sister-Species (Same-Genus)", "Random Unrelated Pairs (Null)", "syntax_gain"),
    run_wtest(sub, layer_name, "Allopatric Cross-Family", "Random Unrelated Pairs (Null)", "syntax_gain"),
    run_wtest(sub, layer_name, "Sympatric Cross-Family",  "Random Unrelated Pairs (Null)", "syntax_gain")
  )
}

tests_tbl <- bind_rows(
  run_layer_tests("Songs"),
  run_layer_tests("Calls")
)

write_csv(tests_tbl, "analysis/tables/session6_dtw_wilcoxon_tests_sc.csv")
cat("\n--- Wilcoxon Tests (Songs-Only & Calls-Only) ---\n")
print(tests_tbl, n = 30, width = 160)

# 3. Publication Figure: Faceted by Songs-Only vs. Calls-Only across 3 Metrics
pair_cols <- c(
  "Sister-Species (Same-Genus)"   = "#1f78b4",
  "Sympatric Cross-Family"        = "#e7298a",
  "Allopatric Cross-Family"       = "#1b9e77",
  "Random Unrelated Pairs (Null)" = "#999999"
)

p_left <- ggplot(dtw, aes(x = pair_type, y = timbre_cosine_dist, fill = pair_type)) +
  geom_boxplot(alpha = 0.82, outlier.alpha = 0.25, outlier.size = 0.9, width = 0.58) +
  facet_grid(layer_label ~ .) +
  scale_fill_manual(values = pair_cols, guide = "none") +
  scale_x_discrete(labels = short_labels) +
  labs(
    title = "A. Frame-Agnostic Timbre/Pitch",
    subtitle = "Time-averaged mel cosine dist (lower = closer)",
    x = NULL, y = "Timbre Cosine Distance"
  ) +
  theme_atlas(base_size = 10.5) +
  theme(
    axis.text.x = element_text(size = 8.5),
    strip.text.y = element_blank(),
    plot.margin = margin(6, 6, 6, 8)
  )

p_mid <- ggplot(dtw, aes(x = pair_type, y = dtw_ordered_dist, fill = pair_type)) +
  geom_boxplot(alpha = 0.82, outlier.alpha = 0.25, outlier.size = 0.9, width = 0.58) +
  facet_grid(layer_label ~ .) +
  scale_fill_manual(values = pair_cols, guide = "none") +
  scale_x_discrete(labels = short_labels) +
  labs(
    title = "B. Ordered Mel-Spectrogram DTW",
    subtitle = "Frame-level sequence alignment (lower = closer)",
    x = NULL, y = "Normalized Cosine DTW Distance"
  ) +
  theme_atlas(base_size = 10.5) +
  theme(
    axis.text.x = element_text(size = 8.5),
    strip.text.y = element_blank(),
    plot.margin = margin(6, 6, 6, 6)
  )

p_right <- ggplot(dtw, aes(x = pair_type, y = syntax_gain, fill = pair_type)) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "#333333", linewidth = 0.45) +
  geom_boxplot(alpha = 0.82, outlier.alpha = 0.25, outlier.size = 0.9, width = 0.58) +
  facet_grid(layer_label ~ .) +
  scale_fill_manual(values = pair_cols, guide = "none") +
  scale_x_discrete(labels = short_labels) +
  labs(
    title = "C. Temporal Syntax Gain",
    subtitle = "DTW_shuf - DTW_ord (> 0 = shared note order)",
    x = NULL, y = "Temporal Syntax Gain"
  ) +
  theme_atlas(base_size = 10.5) +
  theme(
    axis.text.x = element_text(size = 8.5),
    strip.background = element_rect(fill = "#f3f4f6", color = "#d1d5db"),
    strip.text.y = element_text(face = "bold", size = 10.5, angle = 270, margin = margin(l = 6, r = 6)),
    plot.margin = margin(6, 10, 6, 6)
  )

p6_dtw_sc <- p_left + p_mid + p_right +
  plot_annotation(
    title = "Mel-Spectrogram DTW Audit: Songs-Only vs. Calls-Only (RQ5)",
    subtitle = "Strictly separated 5-second Xeno-Canto song clips (top) vs. call clips (bottom) | 64-band log-mel (0.5–10 kHz)",
    caption = "Shuffled-frame DTW (3 permutations) controls for frame-order-independent timbre/pitch. All cross-family pairs are 100% solo recordings.",
    theme = theme(
      plot.title = element_text(face = "bold", size = 13.5, margin = margin(b = 3)),
      plot.subtitle = element_text(color = "#444444", size = 10.5, margin = margin(b = 8)),
      plot.caption = element_text(color = "#666666", size = 8.8, hjust = 0)
    )
  )

ggsave(
  "analysis/figures/fig06_dtw_timbre_vs_syntax_sc.svg",
  p6_dtw_sc,
  width = 13.6,
  height = 7.4,
  device = grDevices::svg
)
cat("Saved analysis/figures/fig06_dtw_timbre_vs_syntax_sc.svg\n")
