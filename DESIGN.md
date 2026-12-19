# Atlas of Birdsong — Editorial Design System (`DESIGN.md`)

## 1. Visual World & Aesthetic Direction
**Reference lineage:** *NYT Graphics*, *The Pudding*, *Audubon Birds of America* folios, and contemporary museum field guides.

**Physical scene:** A sunlit ornithological reading room and specimen table. The 8,812-species bioacoustic landscape is printed like a luminous mineral-pigment cartographic plate on warm archival cotton paper. Interface chrome recedes into crisp hairline-ruled marginalia so the Deck.gl canvas commands the viewport.

**What this system refuses:**
- Dark-navy "AI SaaS dashboard" glassmorphism, neon Tailwind 400-level accents, and decorative CSS grid-line backdrops.
- Card-in-card nesting (borders inside borders) in the Species Drawer and Phylogeny explorer.
- Undersized (< 13px) body copy and colliding raw map labels.

---

## 2. Color Tokens

### Paper & Ink Surfaces
| Token | Hex / Value | Role | Contrast on `--paper` |
|---|---|---|---|
| `--paper` | `#f7f8f9` | Primary gallery cartographic ground | — |
| `--paper-elevated` | `#ffffff` | Floating marginalia, drawer surface, popovers | — |
| `--paper-tint` | `#eef1f4` | Subtle pressed/hover fills, table headers, inactive tracks | — |
| `--ink` | `#14171a` | Primary iron-gall ink (headings, body, active controls) | `17.5:1` |
| `--ink-secondary` | `#3f4750` | Secondary labels, field notes, taxonomic metadata | `9.2:1` |
| `--ink-muted` | `#57606a` | Captions, licenses, subtle counts | `6.1:1` |
| `--rule` | `rgba(20, 23, 26, 0.13)` | Editorial 1px structural hairlines | — |
| `--rule-strong` | `rgba(20, 23, 26, 0.25)` | Active/focused borders, dividers | — |

### Editorial Accents
| Token | Hex | Role |
|---|---|---|
| `--vermilion` | `#b83a24` | Primary editorial accent — cross-family acoustic convergence, active tabs, selected species ring |
| `--vermilion-soft` | `rgba(184, 58, 36, 0.10)` | Soft wash for active states & convergent highlights |
| `--prussian` | `#254e70` | Secondary scientific accent — same-family acoustic neighbors, regional links |
| `--prussian-soft` | `rgba(37, 78, 112, 0.10)` | Soft wash for taxonomic/regional pills |
| `--ochre` | `#a16207` | Deep evolutionary (different-order) badge & Perch 5s window indicator |
| `--sonogram-bg` | `#151412` | High-contrast soot ground exclusively for the live FFT spectrogram plate |

### Avian Order Mineral Pigment Palette (`web/src/colors.ts`)
Natural-history mineral pigments tuned for legibility on `#f5f1e8` archival paper:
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

## 3. Typography
- **Display & Binomial Serif:** `"EB Garamond", Georgia, serif`
  - Masthead title (`1.5rem`, weight 600, tracking `-0.01em`)
  - Species common names (`1.65rem`, weight 600) and italic scientific names (`0.95rem`, italic)
  - Cartographic cluster annotations on the Deck.gl canvas
- **UI & Editorial Sans:** `"Source Sans 3", system-ui, -apple-system, sans-serif`
  - Base body text: **`14px`** (`0.875rem`), line-height `1.5` (zero text below `12px` anywhere in the UI; primary body & controls at `13px–14px`)
- **Data & Measurement Mono:** `"Chivo Mono", ui-monospace, monospace`
  - Reserved strictly for numeric measurements: species counts, similarity percentages (`tabular-nums`), kHz axes, playback timestamps, and Perch 2.0 dimensions.

---

## 4. Layout & Spatial Architecture
1. **Unobstructed Canvas First:**
   - The 8,812-species Acoustic UMAP / World Map fills 100% of the viewport with zero decorative grid lines.
   - Cluster labels use spatial collision filtering so no two labels ever overlap, and gracefully fade as the user zooms in.
2. **Unified Top Editorial Bar:**
   - Top-left: Compact, unboxed-feeling hairline masthead (`Atlas of Birdsong` + live count + clean underlined view tabs `Acoustic | World Map | Phylogeny`).
   - Top-center/right: Single-row streamlined search bar with inline mode pills (`Species · Sound · Photo · Audio`) and collapsible filter drawer — no stacked double-height dark boxes.
3. **Minimal Bottom Marginalia:**
   - Bottom-left: Clean hairline-ruled control strip combining `All | Songs | Calls` vocalization layer switch, `Surprise Me`, `Convergent`, `Orders`, and compact zoom controls.
   - Bottom-right: Quiet inline arc legend (`Cross-family lookalike` in vermilion, `Same-family neighbor` in Prussian blue).
4. **Specimen Folio Drawer (Right):**
   - Full-height archival panel (`392px` on desktop, responsive sheet on mobile) anchored to the right edge with a single crisp left hairline rule (`1px solid var(--rule)`).
   - No card-in-card nesting: sections are separated by clean horizontal hairlines and generous vertical rhythm (`18px–22px`).
   - Species lacking a Creative Commons photograph display a bespoke etched ornithological plate illustration (`/assets/plate-fallback.png`).
   - Live FFT spectrogram sits as a dark-soot archival sonogram plate with warm copper/gold/ivory harmonic ink.
5. **Phylogeny Folio:**
   - 3-column specimen index separated by crisp vertical hairlines instead of 3 floating glass cards.

---

## 5. Motion & Interaction Craft
- Crisp `160ms cubic-bezier(0.22, 1, 0.36, 1)` transitions for drawer slide-in, tab underlines, and hover states.
- Respects `prefers-reduced-motion`.
- Keyboard shortcuts preserved: `/` focus search, `R` random species, `Space` play/pause audio, `Esc` dismiss overlays/drawer.
- Custom themed focus rings (`2px solid var(--vermilion)`), text selection (`rgba(184, 58, 36, 0.16)`), and subtle ink scrollbars.
