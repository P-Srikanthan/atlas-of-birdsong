# Session 1 (R): Join Atlas v4 with AVONET, CladeTree (McTavish et al. 2025), and BirdTree (Jetz et al. 2012)
# Produces:
#   - analysis/cache/master_species.parquet
#   - analysis/cache/cladetree_pruned.rds
#   - analysis/cache/cladetree_phylo_only_pruned.rds
#   - analysis/cache/birdtree_pruned.rds
#   - analysis/tables/session1_coverage_audit.json
#   - analysis/tables/session1_vocal_learning_counts.csv

.libPaths(c("analysis/.r-lib", .Library))

suppressPackageStartupMessages({
  library(ape)
  library(arrow)
  library(readxl)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(jsonlite)
})

cat("=== Session 1 R Join & Coverage Audit ===\n")

# 1. Load Atlas v4 base species table
atlas <- read_parquet("analysis/cache/atlas_base_species.parquet") |>
  as_tibble() |>
  mutate(
    sci_clean = trimws(scientific_name),
    tip_clements = gsub(" ", "_", sci_clean)
  )
cat(sprintf("Loaded Atlas v4 base table: %d species\n", nrow(atlas)))

# 2. Load AVONET2 (eBird/Clements taxonomy)
avonet_ebird_path <- "analysis/cache/avonet/ELEData/TraitData/AVONET2_eBird.xlsx"
sheets_eb <- excel_sheets(avonet_ebird_path)
cat("AVONET2_eBird sheets:", paste(sheets_eb, collapse = ", "), "\n")
target_sheet <- if ("AVONET2_eBird" %in% sheets_eb) "AVONET2_eBird" else sheets_eb[1]
avonet_eb <- read_excel(avonet_ebird_path, sheet = target_sheet) |>
  as_tibble()
cat(sprintf("Loaded AVONET2_eBird: %d rows, %d cols\n", nrow(avonet_eb), ncol(avonet_eb)))

# Also compute total recognized species per genus in AVONET2_eBird
avonet_eb <- avonet_eb |>
  mutate(
    sci_clean = trimws(as.character(Species2)),
    avonet_genus = sub(" .*", "", sci_clean)
  )

avonet_genus_counts <- avonet_eb |>
  distinct(sci_clean, avonet_genus) |>
  count(avonet_genus, name = "genus_size_avonet")

# Select key ecological & morphological columns from AVONET2_eBird
avonet_cols <- intersect(
  c(
    "sci_clean", "Family2", "Order2",
    "Beak.Length_Culmen", "Beak.Length_Nares", "Beak.Width", "Beak.Depth",
    "Tarsus.Length", "Wing.Length", "Kipps.Distance", "Secondary1", "Hand-Wing.Index",
    "Tail.Length", "Mass", "Mass.Source",
    "Habitat", "Habitat.Density", "Migration", "Trophic.Level", "Trophic.Niche",
    "Primary.Lifestyle", "Min.Latitude", "Max.Latitude", "Centroid.Latitude",
    "Centroid.Longitude", "Range.Size"
  ),
  names(avonet_eb)
)
avonet_eb_slim <- avonet_eb |>
  select(all_of(avonet_cols)) |>
  distinct(sci_clean, .keep_all = TRUE) |>
  rename_with(~ gsub("[-.]", "_", .x))

# Load AVONET1_BirdLife (has Range.Size, Centroid.Latitude/Longitude if missing from AVONET2_eBird!)
avonet_bl <- read_csv(
  "analysis/cache/avonet/ELEData/TraitData/AVONET1_BirdLife.csv",
  show_col_types = FALSE
) |>
  mutate(sci_clean = trimws(as.character(Species1))) |>
  select(
    sci_clean,
    bl_Min_Latitude = any_of("Min.Latitude"),
    bl_Max_Latitude = any_of("Max.Latitude"),
    bl_Centroid_Latitude = any_of("Centroid.Latitude"),
    bl_Centroid_Longitude = any_of("Centroid.Longitude"),
    bl_Range_Size = any_of("Range.Size")
  ) |>
  distinct(sci_clean, .keep_all = TRUE)

# Load BirdLife-BirdTree crosswalk for BirdTree matching
crosswalk <- read_csv(
  "analysis/cache/avonet/ELEData/PhylogeneticData/BirdLife-BirdTree crosswalk.csv",
  show_col_types = FALSE
) |>
  mutate(
    bl_sci = trimws(as.character(Species1)),
    bt_sci = trimws(as.character(Species3))
  ) |>
  distinct(bl_sci, .keep_all = TRUE)

# 3. Load Phylogenies
cat("Reading CladeTree (McTavish et al. 2025, Clements 2025)...\n")
cladetree <- read.nexus("analysis/cache/cladetree/summary_dated_clements.nex")
cladetree_phylo <- read.tree("analysis/cache/cladetree/phylo_only_clements_labels_ultrametric.tre")

cat(sprintf("CladeTree summary_dated tips: %d | phylo_only tips: %d\n",
            length(cladetree$tip.label), length(cladetree_phylo$tip.label)))

# Compute Clements 2025 recognized genus sizes from CladeTree
cladetree_genus_counts <- tibble(tip = cladetree$tip.label) |>
  mutate(cladetree_genus = sub("_.*", "", tip)) |>
  count(cladetree_genus, name = "genus_size_cladetree")

cat("Reading BirdTree (Jetz et al. 2012, Hackett Stage 1 MCC)...\n")
birdtree <- read.nexus("analysis/cache/avonet/ELEData/PhylogeneticData/HackettStage1_0001_1000_MCCTreeTargetHeights.nex")
cat(sprintf("BirdTree Hackett Stage 1 MCC tips: %d\n", length(birdtree$tip.label)))

# 4. Join everything into master_species
master <- atlas |>
  left_join(avonet_eb_slim, by = "sci_clean") |>
  left_join(avonet_bl, by = "sci_clean") |>
  left_join(crosswalk |> select(bl_sci, bt_sci), by = c("sci_clean" = "bl_sci")) |>
  left_join(avonet_genus_counts, by = c("genus" = "avonet_genus")) |>
  left_join(cladetree_genus_counts, by = c("genus" = "cladetree_genus")) |>
  mutate(
    # Consolidate geographic coordinates (prefer AVONET BirdLife centroid, fallback to atlas_lat/lon)
    geo_lat = coalesce(bl_Centroid_Latitude, atlas_lat),
    geo_lon = coalesce(bl_Centroid_Longitude, atlas_lon),
    geo_range_size = bl_Range_Size,
    # Phylogeny tip matching
    in_cladetree = tip_clements %in% cladetree$tip.label,
    in_cladetree_phylo_only = tip_clements %in% cladetree_phylo$tip.label,
    tip_birdtree_direct = ifelse(tip_clements %in% birdtree$tip.label, tip_clements, NA_character_),
    tip_birdtree_xwalk = ifelse(!is.na(bt_sci) & gsub(" ", "_", bt_sci) %in% birdtree$tip.label,
                                gsub(" ", "_", bt_sci), NA_character_),
    tip_birdtree = coalesce(tip_birdtree_direct, tip_birdtree_xwalk),
    in_birdtree = !is.na(tip_birdtree),
    has_avonet_mass = !is.na(Mass),
    has_avonet_habitat = !is.na(Habitat_Density),
    # 100%-complete genus flags (for RQ2)
    genus_complete_cladetree = !is.na(genus_size_cladetree) & (genus_size_atlas >= genus_size_cladetree) & (genus_size_cladetree >= 2),
    genus_complete_avonet = !is.na(genus_size_avonet) & (genus_size_atlas >= genus_size_avonet) & (genus_size_avonet >= 2)
  )

# Deduplicate BirdTree tips if multiple Clements splits map to 1 BirdTree tip (track uniquely matched flag)
bt_tip_counts <- master |>
  filter(in_birdtree) |>
  count(tip_birdtree, name = "bt_tip_n")
master <- master |>
  left_join(bt_tip_counts, by = "tip_birdtree") |>
  mutate(birdtree_unique_tip = in_birdtree & bt_tip_n == 1)

# 5. Save pruned trees for fast loading in Sessions 3-5
ct_tips <- unique(master$tip_clements[master$in_cladetree])
cladetree_pruned <- keep.tip(cladetree, ct_tips)
saveRDS(cladetree_pruned, "analysis/cache/cladetree_pruned.rds")

ct_po_tips <- unique(master$tip_clements[master$in_cladetree_phylo_only])
cladetree_po_pruned <- keep.tip(cladetree_phylo, ct_po_tips)
saveRDS(cladetree_po_pruned, "analysis/cache/cladetree_phylo_only_pruned.rds")

bt_tips <- unique(master$tip_birdtree[master$in_birdtree])
birdtree_pruned <- keep.tip(birdtree, bt_tips)
saveRDS(birdtree_pruned, "analysis/cache/birdtree_pruned.rds")

# Save master species table
write_parquet(master, "analysis/cache/master_species.parquet")
cat(sprintf("Saved analysis/cache/master_species.parquet (%d rows x %d cols)\n", nrow(master), ncol(master)))

# 6. Coverage & Missingness Audit
vl_summary <- master |>
  group_by(vocal_learning_group, is_vocal_learner) |>
  summarise(
    n_species = n(),
    pct_of_atlas = round(100 * n() / nrow(master), 2),
    n_with_song_emb = sum(has_song_emb),
    n_with_call_emb = sum(has_call_emb),
    n_with_both_sc = sum(has_song_emb & has_call_emb),
    n_in_cladetree = sum(in_cladetree),
    n_in_birdtree = sum(in_birdtree),
    n_with_avonet_mass = sum(has_avonet_mass),
    median_clips = median(n_clips_total),
    mean_solo_frac = round(mean(solo_frac_total, na.rm = TRUE), 4),
    .groups = "drop"
  ) |>
  arrange(desc(n_species))

write_csv(vl_summary, "analysis/tables/session1_vocal_learning_counts.csv")

audit <- list(
  n_atlas_species = nrow(master),
  n_orders = n_distinct(master$order_name),
  n_families = n_distinct(master$family_sci),
  n_genera = n_distinct(master$genus),
  n_song_atlas = sum(master$has_song_atlas),
  n_song_emb = sum(master$has_song_emb),
  n_call_atlas = sum(master$has_call_atlas),
  n_call_emb = sum(master$has_call_emb),
  n_paired_song_call_emb = sum(master$has_song_emb & master$has_call_emb),
  avonet_ebird_matched = sum(master$has_avonet_mass),
  avonet_ebird_pct = round(100 * mean(master$has_avonet_mass), 2),
  avonet_habitat_matched = sum(master$has_avonet_habitat),
  avonet_habitat_pct = round(100 * mean(master$has_avonet_habitat), 2),
  geo_coords_matched = sum(!is.na(master$geo_lat) & !is.na(master$geo_lon)),
  geo_coords_pct = round(100 * mean(!is.na(master$geo_lat) & !is.na(master$geo_lon)), 2),
  cladetree_matched = sum(master$in_cladetree),
  cladetree_pct = round(100 * mean(master$in_cladetree), 2),
  cladetree_phylo_only_matched = sum(master$in_cladetree_phylo_only),
  cladetree_phylo_only_pct = round(100 * mean(master$in_cladetree_phylo_only), 2),
  birdtree_matched = sum(master$in_birdtree),
  birdtree_pct = round(100 * mean(master$in_birdtree), 2),
  birdtree_unique_matched = sum(master$birdtree_unique_tip),
  n_complete_genera_cladetree = n_distinct(master$genus[master$genus_complete_cladetree]),
  n_species_in_complete_genera_cladetree = sum(master$genus_complete_cladetree),
  n_complete_genera_avonet = n_distinct(master$genus[master$genus_complete_avonet]),
  n_species_in_complete_genera_avonet = sum(master$genus_complete_avonet),
  full_join_cladetree_and_avonet = sum(master$in_cladetree & master$has_avonet_mass & master$has_avonet_habitat)
)

write_json(audit, "analysis/tables/session1_coverage_audit.json", pretty = TRUE, auto_unbox = TRUE)

cat("\n--- Session 1 Coverage Audit Summary ---\n")
for (nm in names(audit)) {
  cat(sprintf("  %-40s: %s\n", nm, audit[[nm]]))
}
cat("\n--- Vocal Learning 5-Group Breakdown ---\n")
print(vl_summary, n = 10, width = 120)
