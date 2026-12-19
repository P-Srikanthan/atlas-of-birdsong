# Figure 01: Vertical 3-panel (a)(b)(c) 100%-stacked bar chart of the harvested Xeno-Canto corpus
source("analysis/scripts/_common.R")

suppressPackageStartupMessages({
  library(jsonlite)
  library(ggplot2)
  library(patchwork)
  library(scales)
})

stats <- fromJSON("data/v4_harvest_stats.json")
total_clips <- stats$total_clips

# (a) Selection Tier
tier_counts_v <- c(
  stats$tier_counts$tier1_solo_AB,
  stats$tier_counts$tier2_nonsolo_AB,
  stats$tier_counts$tier3_solo_C,
  stats$tier_counts$tier4_nonsolo_C
)
tier_pcts_v <- tier_counts_v / total_clips * 100
tier_names_v <- sprintf(
  c("Tier 1: Solo A/B (%.2f%%)", "Tier 2: Non-solo A/B (%.2f%%)", "Tier 3: Solo C (%.2f%%)", "Tier 4: Non-solo C (%.2f%%)"),
  tier_pcts_v
)
df_tier <- data.frame(
  panel = "Selection Tier",
  category = factor(tier_names_v, levels = rev(tier_names_v)),
  count = tier_counts_v,
  pct = tier_counts_v / total_clips
)

# (b) Quality Grade
qual_counts_v <- c(stats$quality_counts$A, stats$quality_counts$B, stats$quality_counts$C)
qual_pcts_v <- qual_counts_v / total_clips * 100
qual_names_v <- sprintf(c("Grade A (%.2f%%)", "Grade B (%.2f%%)", "Grade C (%.2f%%)"), qual_pcts_v)
df_qual <- data.frame(
  panel = "Quality Grade",
  category = factor(qual_names_v, levels = rev(qual_names_v)),
  count = qual_counts_v,
  pct = qual_counts_v / total_clips
)

# (c) Vocalization Type
vtype_counts_v <- c(stats$vocal_type_counts$song, stats$vocal_type_counts$call)
vtype_pcts_v <- vtype_counts_v / total_clips * 100
vtype_names_v <- sprintf(c("Songs (%.2f%%)", "Calls (%.2f%%)"), vtype_pcts_v)
df_vtype <- data.frame(
  panel = "Vocalization Type",
  category = factor(vtype_names_v, levels = rev(vtype_names_v)),
  count = vtype_counts_v,
  pct = vtype_counts_v / total_clips
)

make_stacked_panel <- function(df, title_txt, palette_vals) {
  df$label_txt <- ifelse(df$pct >= 0.08, sprintf("%.1f%%", df$pct * 100), "")
  ggplot(df, aes(x = panel, y = pct, fill = category)) +
    geom_col(width = 0.56, color = "white", linewidth = 0.6) +
    geom_text(
      aes(label = label_txt),
      position = position_stack(vjust = 0.5),
      color = "white",
      fontface = "bold",
      size = 3.6
    ) +
    scale_y_continuous(
      labels = percent_format(accuracy = 1),
      limits = c(0, 1.02),
      expand = expansion(mult = c(0, 0.02))
    ) +
    scale_fill_manual(
      values = palette_vals,
      guide = guide_legend(ncol = 1, reverse = TRUE)
    ) +
    labs(title = title_txt, x = NULL, y = "Percentage of clips (%)", fill = NULL) +
    theme_atlas(base_size = 11) +
    theme(
      axis.text.x = element_blank(),
      axis.ticks.x = element_blank(),
      panel.grid.major.x = element_blank(),
      legend.position = "bottom",
      legend.text = element_text(size = 9.2),
      legend.key.size = unit(0.38, "cm"),
      plot.title = element_text(hjust = 0.5, size = 11, face = "bold")
    )
}

p_a <- make_stacked_panel(
  df_tier,
  "Selection Tier",
  setNames(c("#1f78b4", "#6baed6", "#ff7f00", "#d95f02"), tier_names_v)
)

p_b <- make_stacked_panel(
  df_qual,
  "Quality Grade",
  setNames(c("#238b45", "#74c476", "#fd8d3c"), qual_names_v)
) + labs(y = NULL)

p_c <- make_stacked_panel(
  df_vtype,
  "Vocalization Type",
  setNames(c("#54278f", "#9e9ac8"), vtype_names_v)
) + labs(y = NULL)

combined <- (p_a | p_b | p_c) +
  plot_annotation(
    title = "Harvested Xeno-Canto Audio Corpus Breakdown (n = 46,992 clips)",
    subtitle = "Percentages across selection tiers (96.31% solo), quality grades (97.34% A/B), and vocalization types",
    tag_levels = "a",
    tag_prefix = "(",
    tag_suffix = ")",
    theme = theme_atlas(base_size = 11) +
      theme(
        plot.tag = element_text(face = "bold", size = 12),
        plot.title = element_text(face = "bold", size = 13),
        plot.subtitle = element_text(color = "#444444", size = 10)
      )
  )

dir.create("analysis/figures", recursive = TRUE, showWarnings = FALSE)
out_svg <- "analysis/figures/fig01_corpus_breakdown.svg"
grDevices::svg(out_svg, width = 9.5, height = 5.4, bg = "white")
print(combined)
grDevices::dev.off()
cat("Saved:", out_svg, "\n")
