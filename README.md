# Atlas of Birdsong

An open-source interactive bioacoustic map and comparative analysis of 8,812 bird species across 45 orders, 245 families, and 2,141 genera, built from Xeno-Canto CC-BY recordings, Google Perch 2.0 audio embeddings, BioCLIP 2 visual embeddings, and phylogenetic/trait datasets (CladeTree, BirdTree, and AVONET).

**Live app:** https://atlas-of-birdsong.vercel.app

## What Is Included

- **Interactive WebGL Atlas (`web/`):** 60fps Deck.gl 2D acoustic UMAP and World Map with `All | Songs | Calls` vocalization layers, live Web Audio FFT spectrogram playback via a streaming Xeno-Canto proxy, cross-family acoustic lookalikes computed in full 1,536-D cosine space, multimodal search (species name, plain-English sound description via in-browser `bge-small-en-v1.5` + contrastive adapter, BioCLIP 2 photo similarity, and audio similarity), an interactive collapsible Phylogenetic Tree, and the full Deep Dive analysis report.
- **Data & Embedding Pipeline (`scripts/`):** Reproducible scripts for harvesting solo-preferred Xeno-Canto recordings, extracting Perch 2.0 (1,536-D), BioCLIP 2 (768-D), and BGE-small (384-D) embeddings, trimming intra-species outliers, building the dual Song/Call atlas, geocoding species, and training the Song/Call-conditioned tri-modal contrastive adapter.
- **Statistical Analysis (`analysis/`):** Strictly separated Songs-only (`n = 7,449`) and Calls-only (`n = 7,835`) R and Python analyses covering UMAP distortion, Perch 2.0 confidence confounds, phylogenetic signal, vocal learning, paired Songs vs. Calls asymmetry, AVONET PGLS trait regressions, allopatric vs. sympatric convergence, and a frame-level mel-spectrogram Dynamic Time Warping (DTW) audit.

## Repository Structure

```text
atlas-of-birdsong/
├── README.md
├── DESIGN.md                        # Web app visual and interaction design system
├── AGENTS.md                        # Workspace rules for coding agents
├── pyproject.toml                   # Python dependencies (managed with uv)
├── scripts/                         # Data harvesting, GPU embedding, atlas & adapter build
│   ├── export_manifest.py           # Species metadata, iNaturalist photos, checklists, Wikipedia text
│   ├── harvest_v4_clean.py          # Tiered solo-preferred Xeno-Canto API v3 Song & Call harvester
│   ├── fetch_xc_metadata.py         # Family-level Xeno-Canto call types and recordist remarks
│   ├── 01_extract_embeddings.py     # BioCLIP 2 (768-D photo) & BGE-small (384-D text) extraction
│   ├── 07_extract_v4_logit_window.py# Perch 2.0 (1,536-D) target-logit 5s sliding-window extraction
│   ├── launch_v4_colab_parallel.py  # Parallel Colab L4 orchestrator for Perch 2.0 extraction
│   ├── colab_run_v4_full.py         # Colab worker script for Perch 2.0 extraction
│   ├── 06_build_dual_atlas.py       # Outlier trimming, centroids/medoids, UMAP, HDBSCAN, web export
│   ├── enrich_geo_and_inat.py       # iNaturalist taxon IDs and Xeno-Canto median coordinates
│   ├── geocode_gbif_real.py         # GBIF occurrence medoid geocoding for remaining species
│   ├── 04_train_adapter_v4.py       # Song/Call-conditioned tri-modal contrastive adapter training
│   ├── launch_v4_adapter_colab.py   # Colab T4 orchestrator for adapter training
│   ├── colab_run_adapter_v4.py      # Colab worker script for adapter training
│   └── sync_v4_web.py               # Sync adapter weights and project embeddings to web/public/data/
├── analysis/
│   ├── scripts/                     # Separated Songs-only / Calls-only R and Python analysis scripts
│   │   ├── _common.R                # Shared ggplot2 theme and SVG export helpers
│   │   ├── 00_prepare_song_call_meta.py
│   │   ├── 01_extract_master_tables.py
│   │   ├── 01_join_and_audit.R
│   │   ├── 01_fig01_corpus_breakdown.R
│   │   ├── 02_compute_knn_umap_metrics.py
│   │   ├── 02_audit_songs_calls.R
│   │   ├── 03_phylo_vl_songs_calls.R
│   │   ├── 04_prepare_paired_song_call.py
│   │   ├── 04_songs_vs_calls.R
│   │   ├── 05_avonet_pgls_songs_calls.R
│   │   ├── 06_allopatric_sympatric_sc.R
│   │   ├── 06_dtw_select_pairs_sc.R
│   │   ├── 06_download_audio_clips_sc.py
│   │   ├── 06_compute_mel_dtw_sc.py
│   │   └── 06_dtw_analysis_and_figures_sc.R
│   ├── tables/                      # Output CSV/JSON statistical tables
│   ├── figures/                     # Publication SVG figures (mirrored in web/public/figures/)
│   └── web_export/
│       └── deep_dive_report.md      # Full analysis writeup (mirrored in web/public/report/)
└── web/                             # React 19 + TypeScript + Vite + Deck.gl web app
    ├── api/audio.ts                 # Streaming CORS/Range-aware Xeno-Canto audio proxy
    ├── public/                      # Precomputed atlas binaries, SVGs, report, and fallback plate
    └── src/                         # Frontend views, Deck.gl layers, spectrogram player, search
```

## Summary of Main Findings

All statistical tests were run strictly separately on the Songs-only (`n = 7,449` species) and Calls-only (`n = 7,835` species) 1,536-D Perch 2.0 embedding layers (37,077 curated clips total; 7,178 species with both Songs and Calls). See [analysis/web_export/deep_dive_report.md](analysis/web_export/deep_dive_report.md) for the full writeup, tables, figures, and citations.

- **2D UMAP Distortion & Model Audit:** The top 50 principal components explain only 37.3% (Songs) and 37.5% (Calls) of embedding variance, and 2D UMAP top-10 neighbor Recall@10 drops to 14.2% (Songs) and 13.2% (Calls). All nearest-neighbor and evolutionary tests are therefore computed in full 1,536-D space. Perch 2.0 target-species confidence (`target_logit`) independently predicts taxonomic matching and is controlled in all regression models.
- **Sister-Species Divergence:** The closest 1,536-D acoustic neighbor falls outside the species' own genus for 65.6% of species in Songs and 71.5% in Calls. Even in 100%-complete genera where species have 3 solo clips, the non-genus gap stays at 65.7% in Songs (`n = 865`) and 74.5% in Calls (`n = 886`), consistent with reproductive character displacement.
- **Global Phylogenetic Signal:** Both Songs and Calls show strong global phylogenetic signal across CladeTree, sequenced-only CladeTree, and BirdTree. On CladeTree, Songs reach Pagel's lambda = 0.869-0.927 (median 0.901), Partial Mantel r = 0.2285 (`p = 0.001`), and `K_mult` = 0.1551 (`p = 0.003`); Calls reach median lambda = 0.889, r = 0.1666, and `K_mult` = 0.1486.
- **Vocal Learning Clades:** After controlling for clade size, clip count, Perch confidence, and solo fraction, Parrots show the highest evolutionary cohesion of any group (Genus OR = 2.47 in Songs, 2.97 in Calls), Hummingbirds show strong family clustering but weak genus clustering, and Oscine songbirds match or slightly exceed innate Suboscines.
- **Songs vs. Calls Asymmetry:** Across 7,178 paired species (and under an exact 3-vs-3 clip control, `n = 2,045`), Songs track phylogeny better than Calls (+4.71 percentage points same-family, McNemar `p = 1.6e-11`; +6.40 percentage points same-genus, `p = 6.2e-21`), reversing in hawks/eagles (Accipitriformes) and Hummingbirds.
- **Morphology & Habitat (AVONET PGLS):** Controlling for phylogeny on CladeTree, body and beak size (`z_morph_pc1`) is the primary driver of Acoustic PC1 (Songs `t = -22.32`, Calls `t = -25.14`), while habitat openness (`z_hab_open`) dominates Acoustic PC2 (Songs `t = +29.46`, Calls `t = -32.38`; with a field-soundscape caveat).
- **Cross-Continent Lookalikes & DTW Audit:** Nearly two-thirds of cross-family acoustic lookalikes are allopatric (>3,000 km apart: 63.4% Songs, 63.6% Calls). A frame-level 64-band mel-spectrogram Dynamic Time Warping audit (200 pairs per layer) shows that cross-family lookalikes converge on full-spectrum timbre and pitch (3.5x closer timbre and 7.2x closer pitch than random in Songs) rather than chronological note-sequence syntax (`p = 0.112`), whereas sister-species songs retain significant temporal syntax (`p = 1.2e-4`).

## Running Locally

### Web App

Precomputed atlas data, figures, and the report are already checked into `web/public/`, so you can run the frontend directly:

```bash
cd web
npm install
npm run dev
```

To build for production:

```bash
cd web
npm run build
```

### Reproducing the R and Python Analyses

1. Install Python dependencies with `uv`:

```bash
uv sync
```

2. Install required R packages (`phylolm`, `ape`, `geomorph`, `vegan`, `ggplot2`, `patchwork`, `dplyr`, `readr`, `arrow`, `jsonlite`).
3. Place external reference datasets (CladeTree, BirdTree, and AVONET) and local embedding caches under `data/` (gitignored).
4. Run the analysis pipeline in order from the repository root:

```bash
uv run python analysis/scripts/01_extract_master_tables.py
Rscript analysis/scripts/01_join_and_audit.R
Rscript analysis/scripts/01_fig01_corpus_breakdown.R
uv run python analysis/scripts/00_prepare_song_call_meta.py
uv run python analysis/scripts/02_compute_knn_umap_metrics.py
Rscript analysis/scripts/02_audit_songs_calls.R
Rscript analysis/scripts/03_phylo_vl_songs_calls.R
uv run python analysis/scripts/04_prepare_paired_song_call.py
Rscript analysis/scripts/04_songs_vs_calls.R
Rscript analysis/scripts/05_avonet_pgls_songs_calls.R
Rscript analysis/scripts/06_allopatric_sympatric_sc.R
Rscript analysis/scripts/06_dtw_select_pairs_sc.R
uv run python analysis/scripts/06_download_audio_clips_sc.py
uv run python analysis/scripts/06_compute_mel_dtw_sc.py
Rscript analysis/scripts/06_dtw_analysis_and_figures_sc.R
```

## Credits & Citations

- **Xeno-Canto (CC-BY):** Field recordings harvested via Xeno-Canto API v3 (https://xeno-canto.org). Every recording retains recordist attribution and Creative Commons licensing in the Species Drawer.
- **iNaturalist:** Creative Commons species photographs and live range heatmap tiles (https://www.inaturalist.org).
- **Perch 2.0:** van Merrienboer, B., et al. (2025). *Perch 2.0: The Bittern Lesson for Bioacoustics*. https://doi.org/10.48550/arXiv.2508.04665
- **BioCLIP 2:** Gu, J., et al. (2025). *BioCLIP 2: Emergent properties from scaling hierarchical contrastive learning*. NeurIPS. https://doi.org/10.48550/arXiv.2505.23883
- **BGE-small-en-v1.5:** Xiao, S., et al. (2024). *C-Pack: Packed resources for general Chinese embeddings*. SIGIR 2024. https://doi.org/10.1145/3626772.3657878
- **CladeTree:** McTavish, E. J., et al. (2025). *A complete and dynamic tree of birds*. PNAS, 122(18), e2409658122. https://doi.org/10.1073/pnas.2409658122
- **BirdTree:** Jetz, W., et al. (2012). *The global diversity of birds in space and time*. Nature, 491, 444-448. https://doi.org/10.1038/nature11631
- **AVONET:** Tobias, J. A., et al. (2022). *AVONET: morphological, ecological and geographical data for all birds*. Ecology Letters, 25(3), 581-597. https://doi.org/10.1111/ele.13898
- **AI Assistance:** Built with code generation, statistical scripting, literature verification, and web development assistance from Google Gemini via Antigravity.
