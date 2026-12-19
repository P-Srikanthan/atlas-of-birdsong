# Session 6 Step 4 (R): Statistical Comparison & Figures for Mel-Spectrogram DTW Audit (RQ5)

source("analysis/scripts/_common.R")

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(readr)
  library(ggplot2)
  library(patchwork)
  library(scales)
})

cat("=== Session 6 Part 4: R Statistical Audit of Mel-Spectrogram DTW ===\n")

dtw <- read_csv("analysis/tables/session6_dtw_pair_results.csv", show_col_types = FALSE)

type_levels <- c(
  "Sister-Species (Same-Genus)",
  "Sympatric Cross-Family",
  "Allopatric Cross-Family",
  "Random Unrelated Pairs (Null)"
)
dtw <- dtw |> mutate(pair_type = factor(pair_type, levels = type_levels))

summary_tbl <- dtw |>
  group_by(pair_type) |>
  summarise(
    n_pairs = n(),
    median_perch_cos = round(median(perch_cosine, na.rm = TRUE), 4),
    median_timbre_dist = round(median(timbre_cosine_dist), 4),
    median_centroid_diff_hz = round(median(centroid_diff_hz), 1),
    median_dtw_ordered = round(median(dtw_ordered_dist), 4),
    median_dtw_shuffled = round(median(dtw_shuffled_dist), 4),
    median_syntax_gain = round(median(syntax_gain), 5),
    pct_positive_syntax_gain = round(100 * mean(syntax_gain > 0), 1),
    .groups = "drop"
  )

write_csv(summary_tbl, "analysis/tables/session6_dtw_summary.csv")
print(summary_tbl, width = 150)

# Pairwise Wilcoxon tests
run_wtest <- function(g1, g2, col) {
  x1 <- dtw[[col]][dtw$pair_type == g1]
  x2 <- dtw[[col]][dtw$pair_type == g2]
  wt <- wilcox.test(x1, x2)
  tibble(
    comparison = paste(g1, "vs", g2),
    metric = col,
    med1 = round(median(x1), 5),
    med2 = round(median(x2), 5),
    p_value = wt$p.value
  )
}

tests_tbl <- bind_rows(
  run_wtest("Allopatric Cross-Family", "Random Unrelated Pairs (Null)", "timbre_cosine_dist"),
  run_wtest("Sympatric Cross-Family",  "Random Unrelated Pairs (Null)", "timbre_cosine_dist"),
  run_wtest("Allopatric Cross-Family", "Random Unrelated Pairs (Null)", "dtw_ordered_dist"),
  run_wtest("Sympatric Cross-Family",  "Allopatric Cross-Family",       "dtw_ordered_dist"),
  run_wtest("Sister-Species (Same-Genus)", "Allopatric Cross-Family",   "dtw_ordered_dist"),
  run_wtest("Sister-Species (Same-Genus)", "Allopatric Cross-Family",   "syntax_gain"),
  run_wtest("Allopatric Cross-Family", "Random Unrelated Pairs (Null)", "syntax_gain"),
  run_wtest("Sympatric Cross-Family",  "Random Unrelated Pairs (Null)", "syntax_gain")
)
write_csv(tests_tbl, "analysis/tables/session6_dtw_wilcoxon_tests.csv")
cat("\n--- Wilcoxon Tests (Timbre vs. Ordered DTW vs. Syntax Gain) ---\n")
print(tests_tbl, n = 15, width = 140)

# Publication Figure 6B: Timbre Distance vs. Ordered DTW vs. Syntax Gain
pair_cols <- c(
  "Sister-Species (Same-Genus)"   = "#1f78b4",
  "Sympatric Cross-Family"        = "#e7298a",
  "Allopatric Cross-Family"       = "#1b9e77",
  "Random Unrelated Pairs (Null)" = "#999999"
)

p6b_left <- ggplot(dtw, aes(x = pair_type, y = timbre_cosine_dist, fill = pair_type)) +
  geom_boxplot(alpha = 0.82, outlier.alpha = 0.25, width = 0.58) +
  scale_fill_manual(values = pair_cols, guide = "none") +
  labs(
    title = "A. Frame-Agnostic Timbre/Pitch Distance",
    subtitle = "Time-averaged mel-spectrum cosine dist (lower = closer)",
    x = NULL, y = "Timbre Cosine Distance"
  ) +
  theme_atlas() +
  theme(axis.text.x = element_text(angle = 22, hjust = 1), plot.margin = margin(5, 5, 5, 42))

p6b_mid <- ggplot(dtw, aes(x = pair_type, y = dtw_ordered_dist, fill = pair_type)) +
  geom_boxplot(alpha = 0.82, outlier.alpha = 0.25, width = 0.58) +
  scale_fill_manual(values = pair_cols, guide = "none") +
  labs(
    title = "B. Ordered Mel-Spectrogram DTW Distance",
    subtitle = "Frame-level sequence alignment (Kogan & Margoliash 1998)",
    x = NULL, y = "Normalized Cosine DTW Distance"
  ) +
  theme_atlas() +
  theme(axis.text.x = element_text(angle = 20, hjust = 1))

p6b_right <- ggplot(dtw, aes(x = pair_type, y = syntax_gain, fill = pair_type)) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "#333333") +
  geom_boxplot(alpha = 0.82, outlier.alpha = 0.25, width = 0.58) +
  scale_fill_manual(values = pair_cols, guide = "none") +
  labs(
    title = "C. Temporal Syntax Gain",
    subtitle = "DTW_shuf - DTW_ord (> 0 = shared note order)",
    x = NULL, y = "Temporal Syntax Gain"
  ) +
  theme_atlas() +
  theme(axis.text.x = element_text(angle = 22, hjust = 1), plot.margin = margin(5, 12, 5, 5))

p6_dtw <- p6b_left + p6b_mid + p6b_right +
  plot_annotation(
    title = "Mel-Spectrogram DTW Audit: Shared Timbre/Pitch vs. Shared Note-Sequence Syntax (RQ5)",
    caption = "Source: 5-second Xeno-Canto windows from Atlas of Birdsong v4. Shuffled-frame DTW controls for frame-order-independent timbre."
  )

ggsave("analysis/figures/fig06_dtw_timbre_vs_syntax.png", p6_dtw, width = 13.0, height = 5.2, dpi = 300)
ggsave("analysis/figures/fig06_dtw_timbre_vs_syntax.svg", p6_dtw, width = 13.0, height = 5.2, device = grDevices::svg)
cat("Saved analysis/figures/fig06_dtw_timbre_vs_syntax.png & .svg\n")
