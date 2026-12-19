# Atlas of Birdsong

An open-source, interactive WebGL bioacoustic atlas of the world's bird vocalizations powered by **Google Perch 2.0**, **BioCLIP-2**, and a tri-modal contrastive sound-description adapter.

## Features
- **60fps WebGL Bioacoustic Map** (`Deck.gl` `ScatterplotLayer` + `LineLayer` + zoom-dependent `TextLayer` HDBSCAN cluster labels)
- **Instant Audio & Live Spectrogram** — click any species to hear its medoid recording at the highest bird-band energy 5s window with real-time Web Audio spectrogram
- **Cross-Family Acoustic Lookalikes** — precomputed top-10 nearest neighbors in full 1536-D Perch 2.0 cosine space, explicitly flagging unrelated families that evolved convergent vocalizations
- **Multimodal Search**:
  - Species name / scientific name / family
  - Plain-English sound description (in-browser `bge-small-en-v1.5` + trained contrastive adapter)
  - Bird photo similarity (`BioCLIP-2` 768-D embeddings)
  - Audio clip similarity
- **Filters**: Order, Family, Regional Checklist, and "Cross-family lookalikes only"

## Pipeline
1. `scripts/export_manifest.py` — exports species, CC-licensed iNaturalist photos, Xeno-Canto audio URLs, regional checklists, and Wikipedia vocalization descriptions
2. `scripts/01_extract_embeddings.py` — GPU pipeline (Perch 2.0 1536-D audio + BioCLIP-2 768-D photo + BGE-small 384-D text) with resumable Hugging Face Hub shard checkpoints
3. `scripts/02_build_atlas.py` — medoid selection, 2D UMAP projection, HDBSCAN auto-labeled clusters, full-dim cosine neighbors, and compact `float16` frontend binaries
4. `scripts/03_train_adapter.py` — tri-modal InfoNCE contrastive adapter aligning `audio <-> photo <-> sound descriptions`
5. `web/` — Vite + React + TypeScript + Deck.gl interactive frontend

## Running the Web App
```bash
cd web
npm install
npm run dev
```
