# Atlas of Birdsong - Editorial Design System (`DESIGN.md`)

## 1. Visual Direction
**Reference lineage:** *NYT Graphics*, *The Pudding*, *Audubon Birds of America* folios, and contemporary museum field guides.

**Visual ground:** A sunlit ornithological reading room and specimen table. The 8,812-species bioacoustic landscape sits like a mineral-pigment cartographic plate on cool archival paper (`#f7f8f9`). Interface chrome stays minimal with crisp 1px hairline rules so the Deck.gl canvas and analytical views remain the primary focus.

**What this system avoids:**
- Dark-navy glassmorphism, neon Tailwind 400-level accents, and decorative CSS grid-line backdrops.
- Card-in-card nesting (borders inside borders) in the Species Drawer, Phylogeny Tree, and Deep Dive Report.
- Undersized body copy and overlapping raw map labels.

---

## 2. Color Tokens (`web/src/styles.css`)

### Paper & Ink Surfaces
| Token | Hex / Value | Role | Contrast on `--paper` |
|---|---|---|---|
| `--paper` | `#f7f8f9` | Primary cartographic and reading ground | - |
| `--paper-elevated` | `#ffffff` | Floating marginalia, drawer surface, popovers, report paper | - |
| `--paper-tint` | `#eef1f4` | Subtle pressed/hover fills, table headers, inactive tracks | - |
| `--paper-hover` | `#e3e8ed` | Interactive hover surface | - |
| `--ink` | `#14171a` | Primary ink (headings, body text, active controls) | `17.5:1` |
| `--ink-secondary` | `#3f4750` | Secondary labels, field notes, taxonomic metadata | `9.2:1` |
| `--ink-muted` | `#57606a` | Captions, licenses, subtle counts | `6.1:1` |
| `--rule` | `rgba(20, 23, 26, 0.13)` | Editorial 1px structural hairlines | - |
| `--rule-strong` | `rgba(20, 23, 26, 0.25)` | Active/focused borders and dividers | - |

### Editorial Accents
| Token | Hex / Value | Role |
|---|---|---|
| `--vermilion` | `#b83a24` | Primary accent - cross-family acoustic convergence, active tabs, selected species ring, inline citation highlights |
| `--vermilion-soft` | `rgba(184, 58, 36, 0.09)` | Soft wash for active states and convergent highlights |
| `--prussian` | `#254e70` | Secondary scientific accent - same-family acoustic neighbors, regional links |
| `--prussian-soft` | `rgba(37, 78, 112, 0.09)` | Soft wash for taxonomic and regional pills |
| `--ochre` | `#92560a` | Deep evolutionary (different-order) badge and Perch 5s window indicator |
| `--ochre-soft` | `rgba(146, 86, 10, 0.11)` | Soft wash for ochre badges |
| `--sonogram-bg` | `#15171a` | High-contrast dark ground exclusively for the live FFT spectrogram plate |

### Avian Order Mineral Pigment Palette (`web/src/colors.ts`)
Natural-history mineral pigments tuned for legibility on `#f7f8f9` paper:
- **Passeriformes (Songbirds):** Prussian Slate Blue `#2f5d8c`
- **Apodiformes (Hummingbirds & Swifts):** Verdigris `#2a7f62`
- **Piciformes (Woodpeckers & Toucans):** Burnt Sienna `#c25929`
- **Psittaciformes (Parrots):** Olive Chartreuse `#6b8e23`
- **Strigiformes (Owls):** Deep Plum `#6d4c7d`
- **Accipitriformes (Hawks & Eagles):** Carmine Rust `#a63232`
- **Falconiformes (Falcons):** Rose Madder `#b8405e`
- **Charadriiformes (Shorebirds & Gulls):** Cerulean `#247ba0`
- **Columbiformes (Pigeons & Doves):** Mauve Clay `#9e5274`
- **Galliformes (Pheasants & Grouse):** Raw Ochre `#b58319`
- **Anseriformes (Waterfowl):** Deep Teal `#1e6f73`
- **Cuculiformes (Cuckoos):** Indigo `#48548c`
- **Coraciiformes (Kingfishers):** Peacock Teal `#177e89`
- **Caprimulgiformes (Nightjars):** Dusk Violet `#5e548e`
- **Gruiformes (Cranes & Rails):** Warm Terracotta `#c96f3b`
- **Pelecaniformes (Herons & Pelicans):** Steel Blue `#3a7ca5`
- **Trogoniformes (Trogons):** Viridian `#2e7d4f`
- **Bucerotiformes (Hornbills):** Amber Ochre `#b36a1b`

---

## 3. Typography (`web/index.html`, `web/src/styles.css`)
- **Headings (`--font-heading`):** `"Helvetica Neue", Helvetica, Arial, sans-serif`
  - Used for masthead title, view headings, section headings (`h1`-`h4`), and species common names, with tight tracking (`-0.02em`).
- **Body & Editorial UI (`--font-sans`):** `"Lato", "Trebuchet MS", system-ui, -apple-system, sans-serif`
  - Base body text: `15.5px`, line-height `1.55`, antialiasing and `optimizeLegibility` enabled.
- **Data & Measurement Mono (`--font-mono`):** `"Chivo Mono", ui-monospace, monospace`
  - Reserved for numeric measurements: species counts, similarity percentages (`tabular-nums`), kHz axes, playback timestamps, and embedding dimensions.

---

## 4. Layout & Views

1. **Unobstructed Canvas First (`App.tsx`, `WorldMapView.tsx`):**
   - The 8,812-species Acoustic UMAP and World Map fill 100% of the viewport with zero decorative grid lines.
   - Cluster labels use spatial collision filtering so labels never overlap, and fade smoothly when zooming in.
2. **Unified Top Editorial Bar:**
   - Top-left: Compact hairline masthead (`Atlas of Birdsong` + live count + underlined view tabs: `Acoustic | World Map | Phylogeny | Deep Dive | Methodology`).
   - Top-center/right: Single-row search bar with inline mode pills (`Species`, `Sound`, `Photo`, `Audio`) and collapsible filter drawer.
3. **Minimal Bottom Marginalia:**
   - Bottom-left: Hairline-ruled control strip combining the `All | Songs | Calls` vocalization layer switch, `Surprise Me`, `Convergent`, `Orders`, and zoom controls.
   - Bottom-right: Quiet inline arc legend (`Cross-family lookalike` in vermilion, `Same-family neighbor` in Prussian blue).
4. **Specimen Folio Drawer (`SpeciesDrawer.tsx`, `SpectrogramPlayer.tsx`):**
   - Full-height panel (`392px` on desktop, responsive sheet on mobile) anchored to the right edge with a 1px left hairline rule (`1px solid var(--rule)`).
   - Sections are separated by horizontal hairlines rather than nested cards.
   - Species without a Creative Commons photograph display an etched ornithological plate fallback (`/assets/plate-fallback.jpg`).
   - Live FFT spectrogram renders on a dark `--sonogram-bg` plate with copper/gold/ivory harmonic ink.
5. **Collapsible Interactive Phylogenetic Tree (`PhylogenyView.tsx`):**
   - Hierarchical expandable tree (`Order -> Family -> Species`) sorted by species richness, with a live taxonomic search filter, expand/collapse controls, average cross-family convergence metrics, direct audio playback triggers, and one-click jump-to-order / jump-to-family buttons into the Acoustic or World Map.
6. **Deep Dive Analysis Report (`DeepDiveReportView.tsx`):**
   - Loads `web/public/report/deep_dive_report.md` and renders structured sections, tables, and embedded publication SVG figures (`web/public/figures/*.svg`).
   - Parses author-year inline citations and turns them into clickable buttons that scroll to and highlight the corresponding entry in a sticky right-hand Reference side panel with direct DOI links.
7. **Methodology View (`MethodologyView.tsx`):**
   - Summarizes the data sources, Perch 2.0 / BioCLIP 2 / BGE-small pipeline, and attribution credits.

---

## 5. Audio Streaming Architecture (`web/api/audio.ts`)
- Vercel serverless function at `/api/audio?url=...` acting as a CORS-friendly streaming proxy for Xeno-Canto audio playback and Web Audio API spectrogram analysis.
- Strictly allowlists `https://xeno-canto.org/` URLs (no open proxy).
- Streams upstream chunks directly via `Readable.fromWeb` instead of buffering full MP3 files in memory, so playback starts on the first kilobytes.
- Forwards HTTP `Range` headers (`206 Partial Content`) so seeking directly to the Perch 2.0 5-second vocalization window is immediate.
- Sets CDN caching (`Cache-Control: public, max-age=3600, s-maxage=86400, stale-while-revalidate=604800`) so Vercel Edge caches repeated listens.

---

## 6. Motion & Accessibility
- Transitions use `160ms cubic-bezier(0.22, 1, 0.36, 1)` for drawer slide-in, tab underlines, and hover states.
- Respects `prefers-reduced-motion`.
- Keyboard shortcuts: `/` focus search, `R` random species, `Space` play/pause audio, `Esc` dismiss overlays/drawer.
- Custom focus rings (`2px solid var(--vermilion)`), text selection (`rgba(184, 58, 36, 0.16)`), and thin ink scrollbars.
