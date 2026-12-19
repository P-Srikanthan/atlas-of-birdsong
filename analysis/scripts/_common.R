# Shared R helpers & cohesive publication-grade ggplot2 theme for Atlas of Birdsong v4 analysis

.libPaths(c("analysis/.r-lib", .Library))

VL_COLORS <- c(
  "Oscines"           = "#1f78b4",
  "Parrots"           = "#33a02c",
  "Hummingbirds"      = "#e31a1c",
  "Suboscines"        = "#ff7f00",
  "Other_NonLearners" = "#6a3d9a"
)

VL_LABELS <- c(
  "Oscines"           = "Oscines (Passeri)",
  "Parrots"           = "Parrots (Psittaciformes)",
  "Hummingbirds"      = "Hummingbirds (Trochilidae)",
  "Suboscines"        = "Suboscines (Tyranni)",
  "Other_NonLearners" = "Other Non-Learners"
)

theme_atlas <- function(base_size = 11) {
  ggplot2::theme_minimal(base_size = base_size) +
    ggplot2::theme(
      plot.title = ggplot2::element_text(face = "bold", size = base_size + 2, margin = ggplot2::margin(b = 4)),
      plot.subtitle = ggplot2::element_text(color = "#444444", size = base_size - 0.5, margin = ggplot2::margin(b = 10)),
      plot.caption = ggplot2::element_text(color = "#666666", size = base_size - 2, hjust = 0),
      panel.grid.minor = ggplot2::element_blank(),
      panel.grid.major = ggplot2::element_line(color = "#e8e8e8", linewidth = 0.35),
      axis.title = ggplot2::element_text(face = "bold", size = base_size),
      legend.title = ggplot2::element_text(face = "bold", size = base_size - 0.5),
      strip.text = ggplot2::element_text(face = "bold", size = base_size - 0.5),
      plot.background = ggplot2::element_rect(fill = "white", color = NA),
      panel.background = ggplot2::element_rect(fill = "white", color = NA)
    )
}
