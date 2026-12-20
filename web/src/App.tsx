import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import DeckGL from "@deck.gl/react";
import { OrthographicView, LinearInterpolator } from "@deck.gl/core";
import { ScatterplotLayer, LineLayer, TextLayer } from "@deck.gl/layers";
import {
  Search,
  Sparkles,
  Shuffle,
  Compass,
  Filter,
  RotateCcw,
  Volume2,
  X,
  Plus,
  Minus,
  Layers,
  Globe2,
  GitBranch,
  BookOpen,
  FileText,
  Star,
  HelpCircle,
} from "lucide-react";
import { AtlasPayload, AtlasTab, SearchHit, SearchMode, SpeciesRecord, VocalLayer, VocalLayerOverlay } from "./types";
import { getOrderColor, rgbToCss } from "./colors";
import { embeddingStore } from "./embeddings";
import { SpeciesDrawer } from "./components/SpeciesDrawer";
import { WorldMapView } from "./components/WorldMapView";
import { PhylogenyView } from "./components/PhylogenyView";
import { MethodologyView } from "./components/MethodologyView";
import { DeepDiveReportView } from "./components/DeepDiveReportView";

const SOUND_PRESETS = [
  "melodious flute whistle",
  "deep booming hoot",
  "harsh metallic rattle",
  "high-pitched insect-like trill",
  "rapid liquid warble",
  "nasal honking call",
];

// Hoisted module-level view so DeckGL doesn't reallocate on every render
const ORTHO_VIEW = new OrthographicView({ id: "ortho" });

interface OrthoViewState {
  target: [number, number, number];
  zoom: number;
  transitionDuration?: number;
  transitionInterpolator?: any;
}

const INITIAL_VIEW: OrthoViewState = {
  target: [0, 0, 0],
  zoom: typeof window !== "undefined" && window.innerWidth < 640 ? 0.85 : 2.0,
};

export default function App() {
  const [atlas, setAtlas] = useState<AtlasPayload | null>(null);
  const [loadErr, setLoadErr] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<AtlasTab>(() => {
    const p = new URLSearchParams(window.location.search).get("tab");
    return p === "world" || p === "phylogeny" || p === "report" || p === "about" ? p : "acoustic";
  });
  const [vocalLayer, setVocalLayer] = useState<VocalLayer>("all");
  const [songOverlay, setSongOverlay] = useState<VocalLayerOverlay | null>(null);
  const [callOverlay, setCallOverlay] = useState<VocalLayerOverlay | null>(null);
  const [loadingLayer, setLoadingLayer] = useState<boolean>(false);

  const [viewState, setViewState] = useState<OrthoViewState>(INITIAL_VIEW);
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);
  const [autoPlayNext, setAutoPlayNext] = useState<boolean>(true);
  const [historyStack, setHistoryStack] = useState<number[]>([]);
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const [hoverPos, setHoverPos] = useState<{ x: number; y: number }>({ x: 0, y: 0 });

  // Filters & Legend
  const [orderFilters, setOrderFilters] = useState<string[]>([]);
  const [familyFilter, setFamilyFilter] = useState<string>("ALL");
  const [regionFilter, setRegionFilter] = useState<string>("ALL");
  const [xfamOnly, setXfamOnly] = useState<boolean>(false);
  const [showFilters, setShowFilters] = useState<boolean>(false);
  const [showLegend, setShowLegend] = useState<boolean>(false);
  const [showGuide, setShowGuide] = useState<boolean>(false);

  // Search
  const [searchMode, setSearchMode] = useState<SearchMode>("species");
  const [query, setQuery] = useState<string>("");
  const [searchHits, setSearchHits] = useState<SearchHit[]>([]);
  const [searchStatus, setSearchStatus] = useState<string>("");
  const [showDropdown, setShowDropdown] = useState<boolean>(false);
  const [githubStars, setGithubStars] = useState<number | null>(null);

  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const searchDockRef = useRef<HTMLDivElement | null>(null);
  const searchReqIdRef = useRef<number>(0);

  useEffect(() => {
    fetch("https://api.github.com/repos/P-Srikanthan/atlas-of-birdsong")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d && typeof d.stargazers_count === "number") {
          setGithubStars(d.stargazers_count);
        }
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    fetch("/data/atlas_points.json")
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((data: AtlasPayload) => {
        setAtlas(data);
      })
      .catch((e) => setLoadErr(`Failed to load atlas data: ${e.message}`));
  }, []);

  // Lazily fetch Song-only or Call-only dedicated UMAP + neighbor overlay when selected
  useEffect(() => {
    if (vocalLayer === "song" && !songOverlay) {
      setLoadingLayer(true);
      fetch("/data/atlas_songs.json")
        .then((r) => (r.ok ? r.json() : null))
        .then((d: VocalLayerOverlay | null) => {
          if (d) setSongOverlay(d);
          else setVocalLayer("all");
        })
        .catch(() => setVocalLayer("all"))
        .finally(() => setLoadingLayer(false));
    } else if (vocalLayer === "call" && !callOverlay) {
      setLoadingLayer(true);
      fetch("/data/atlas_calls.json")
        .then((r) => (r.ok ? r.json() : null))
        .then((d: VocalLayerOverlay | null) => {
          if (d) setCallOverlay(d);
          else setVocalLayer("all");
        })
        .catch(() => setVocalLayer("all"))
        .finally(() => setLoadingLayer(false));
    }
  }, [vocalLayer, songOverlay, callOverlay]);

  // Active atlas view merging Song-only or Call-only coordinates, recordings, & lookalikes
  const activeAtlas = useMemo<AtlasPayload | null>(() => {
    if (!atlas) return null;
    const ov = vocalLayer === "song" ? songOverlay : vocalLayer === "call" ? callOverlay : null;
    if (!ov) return atlas;
    const mapped = atlas.species.map((sp) => {
      const e = ov.entries[String(sp.i)];
      if (!e) return sp;
      return {
        ...sp,
        x: e.x,
        y: e.y,
        c: e.c,
        aud: e.aud,
        audStart: e.audStart,
        audAttr: e.audAttr,
        audLic: e.audLic,
        nn: e.nn,
        xfam: e.xfam,
        xfamMax: e.xfamMax,
      };
    });
    return {
      meta: {
        ...atlas.meta,
        clusters: ov.clusters,
      },
      species: mapped,
    };
  }, [atlas, vocalLayer, songOverlay, callOverlay]);

  const activeLayerEntries =
    vocalLayer === "song" ? songOverlay?.entries : vocalLayer === "call" ? callOverlay?.entries : null;

  // Dismiss search dropdown on outside click
  useEffect(() => {
    const onPointerDown = (e: MouseEvent) => {
      if (searchDockRef.current && !searchDockRef.current.contains(e.target as Node)) {
        setShowDropdown(false);
      }
    };
    document.addEventListener("mousedown", onPointerDown);
    return () => document.removeEventListener("mousedown", onPointerDown);
  }, []);

  // Drawer-aware camera flyTo (offsets slightly so selected bird centers in left viewport)
  const flyToSpecies = useCallback(
    (idx: number, autoPlay = true, pushHistory = true) => {
      if (!atlas) return;
      const sp = atlas.species[idx];
      if (!sp) return;
      setAutoPlayNext(autoPlay);
      if (pushHistory && selectedIdx !== null && selectedIdx !== idx) {
        setHistoryStack((prev) => [...prev.slice(-19), selectedIdx]);
      }
      setSelectedIdx(idx);
      setShowDropdown(false);
      setViewState((prev) => {
        const nextZoom = Math.max(prev.zoom, 3.6);
        // Offset target X right by ~160 screen pixels in world units so bird centers cleanly left of the 376px drawer
        const worldOffsetX = window.innerWidth > 900 ? 150 / Math.pow(2, nextZoom) : 0;
        return {
          ...prev,
          target: [sp.x + worldOffsetX, sp.y, 0],
          zoom: nextZoom,
          transitionDuration: 520,
          transitionInterpolator: new LinearInterpolator(["target", "zoom"]),
        };
      });
    },
    [atlas, selectedIdx]
  );

  const goBackSpecies = useCallback(() => {
    if (historyStack.length === 0) return;
    const prevIdx = historyStack[historyStack.length - 1];
    setHistoryStack((s) => s.slice(0, -1));
    flyToSpecies(prevIdx, true, false);
  }, [historyStack, flyToSpecies]);

  // Top 15% cross-family convergence threshold
  const xfamThreshold = useMemo(() => {
    if (!atlas || atlas.species.length === 0) return 0.55;
    const vals = atlas.species.map((s) => s.xfamMax).sort((a, b) => b - a);
    return vals[Math.min(vals.length - 1, Math.floor(vals.length * 0.15))] ?? 0.55;
  }, [atlas]);

  // Precomputed top convergent species (memoized once per atlas)
  const topConvergentIndices = useMemo(() => {
    if (!atlas) return [];
    return [...atlas.species]
      .filter((s) => s.xfamMax > 0 && s.xfamMax < 0.999)
      .sort((a, b) => b.xfamMax - a.xfamMax)
      .slice(0, 20)
      .map((s) => s.i);
  }, [atlas]);

  // Order counts for interactive Color Legend
  const orderStats = useMemo(() => {
    if (!atlas) return [];
    const counts = new Map<string, number>();
    for (const sp of atlas.species) {
      counts.set(sp.ord, (counts.get(sp.ord) || 0) + 1);
    }
    return Array.from(counts.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 14);
  }, [atlas]);

  // Families dynamically scoped to the currently selected Order!
  const toggleOrderFilter = useCallback((ord: string) => {
    setOrderFilters((prev) =>
      prev.includes(ord) ? prev.filter((o) => o !== ord) : [...prev, ord]
    );
    setFamilyFilter("ALL");
  }, []);

  const availableFamilies = useMemo(() => {
    if (!atlas) return [];
    const ordSet = orderFilters.length > 0 ? new Set(orderFilters) : null;
    const counts = new Map<string, number>();
    for (const sp of atlas.species) {
      if (ordSet && !ordSet.has(sp.ord)) continue;
      counts.set(sp.fam, (counts.get(sp.fam) || 0) + 1);
    }
    return Array.from(counts.entries()).sort((a, b) => a[0].localeCompare(b[0]));
  }, [atlas, orderFilters]);

  // Filtered set of species indices (also respects active Song-only / Call-only vocal layer)
  const visibleMask = useMemo(() => {
    if (!activeAtlas) return new Set<number>();
    const ordSet = orderFilters.length > 0 ? new Set(orderFilters) : null;
    const set = new Set<number>();
    for (const sp of activeAtlas.species) {
      if (activeLayerEntries && !activeLayerEntries[String(sp.i)]) continue;
      if (ordSet && !ordSet.has(sp.ord)) continue;
      if (familyFilter !== "ALL" && sp.fam !== familyFilter) continue;
      if (regionFilter !== "ALL" && !sp.reg.includes(regionFilter)) continue;
      if (xfamOnly && sp.xfamMax < xfamThreshold) continue;
      set.add(sp.i);
    }
    return set;
  }, [activeAtlas, activeLayerEntries, orderFilters, familyFilter, regionFilter, xfamOnly, xfamThreshold]);

  const hasActiveFilters =
    orderFilters.length > 0 || familyFilter !== "ALL" || regionFilter !== "ALL" || xfamOnly;

  const clearAllFilters = () => {
    setOrderFilters([]);
    setFamilyFilter("ALL");
    setRegionFilter("ALL");
    setXfamOnly(false);
  };

  // Search highlight set
  const searchHitSet = useMemo(() => new Set(searchHits.map((h) => h.index)), [searchHits]);

  // Instant species name & lexical sound search
  useEffect(() => {
    if (!atlas) return;
    const q = query.trim().toLowerCase();
    if (!q) {
      setSearchHits([]);
      setSearchStatus("");
      return;
    }

    if (searchMode === "species") {
      const scored: SearchHit[] = [];
      for (const sp of atlas.species) {
        const n = sp.name.toLowerCase();
        const s = sp.sci.toLowerCase();
        const f = sp.fam.toLowerCase();
        const c = sp.code.toLowerCase();
        let score = 0;
        if (n === q || c === q) score = 1.0;
        else if (n.startsWith(q)) score = 0.92;
        else if (n.includes(q)) score = 0.8;
        else if (s.includes(q)) score = 0.72;
        else if (f.includes(q)) score = 0.6;
        if (score > 0) scored.push({ index: sp.i, score });
      }
      scored.sort((a, b) => b.score - a.score);
      setSearchHits(scored.slice(0, 25));
      setShowDropdown(true);
      setSearchStatus(`${scored.length} species match`);
      return;
    }

    if (searchMode === "sound") {
      const tokens = q.split(/\s+/).filter((t) => t.length >= 2);
      const lex: SearchHit[] = [];
      for (const sp of atlas.species) {
        const hay = `${sp.voc} ${sp.fam} ${sp.name}`.toLowerCase();
        let hits = 0;
        for (const t of tokens) {
          if (hay.includes(t)) hits++;
        }
        if (hits > 0) {
          lex.push({ index: sp.i, score: hits / tokens.length, reason: "Vocalization text" });
        }
      }
      lex.sort((a, b) => b.score - a.score);
      setSearchHits(lex.slice(0, 20));
      setShowDropdown(true);
      setSearchStatus(
        lex.length
          ? `${lex.length} text matches · press Enter for v2 neural search`
          : "Press Enter for v2 neural sound search"
      );
    }
  }, [atlas, query, searchMode]);

  // Trigger neural contrastive sound-description search with request-ID guard
  const runNeuralSoundSearch = useCallback(
    async (textQuery: string): Promise<boolean> => {
      if (!atlas || !textQuery.trim()) return false;
      const reqId = ++searchReqIdRef.current;
      setShowDropdown(true);
      setSearchStatus("Running v2 contrastive sound-description adapter…");
      const res = await embeddingStore.searchBySoundDescription(
        textQuery.trim(),
        atlas.meta.textDim,
        24,
        (s) => {
          if (reqId !== searchReqIdRef.current) return;
          if (s === "loading") setSearchStatus("Loading BGE-small text encoder (one-time ~33 MB)…");
          if (s === "error") setSearchStatus("Neural model unavailable - showing text matches");
        }
      );
      if (reqId !== searchReqIdRef.current) return false;
      if (res && res.length > 0) {
        setSearchHits(res.map((r) => ({ ...r, reason: "v2 Contrastive Adapter" })));
        setSearchStatus(`Top ${res.length} acoustic matches via v2 Contrastive Adapter`);
        return true;
      }
      setSearchStatus("Neural search unavailable - try another phrase or species name");
      return false;
    },
    [atlas]
  );

  const surpriseMe = useCallback(() => {
    if (!atlas) return;
    const pool = Array.from(visibleMask);
    if (pool.length === 0) return;
    const idx = pool[Math.floor(Math.random() * pool.length)];
    flyToSpecies(idx, true);
  }, [atlas, visibleMask, flyToSpecies]);

  const jumpTopConvergent = useCallback(() => {
    if (topConvergentIndices.length === 0) return;
    const pick = topConvergentIndices[Math.floor(Math.random() * topConvergentIndices.length)];
    flyToSpecies(pick, true);
  }, [topConvergentIndices, flyToSpecies]);

  const resetView = useCallback(() => {
    setViewState({
      ...INITIAL_VIEW,
      transitionDuration: 480,
      transitionInterpolator: new LinearInterpolator(["target", "zoom"]),
    });
  }, []);

  const stepZoom = useCallback((delta: number) => {
    setViewState((prev) => ({
      ...prev,
      zoom: Math.max(-0.5, Math.min(8, prev.zoom + delta)),
      transitionDuration: 220,
      transitionInterpolator: new LinearInterpolator(["zoom"]),
    }));
  }, []);

  // Global keyboard shortcuts: / to search, Esc to close, R for Surprise Me
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      const inInput = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
      if (e.key === "Escape") {
        if (showDropdown) setShowDropdown(false);
        else if (showFilters) setShowFilters(false);
        else if (showLegend) setShowLegend(false);
        else if (selectedIdx !== null) setSelectedIdx(null);
        return;
      }
      if (inInput) return;
      if (e.key === "/") {
        e.preventDefault();
        setSearchMode("species");
        setTimeout(() => searchInputRef.current?.focus(), 0);
      } else if (e.key === "r" || e.key === "R") {
        surpriseMe();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [showDropdown, showFilters, showLegend, selectedIdx, surpriseMe]);

  // Active species for neighbor arcs (selected takes priority over hovered)
  const activeIdx = selectedIdx ?? hoveredIdx;
  const activeSpecies = activeAtlas && activeIdx !== null ? activeAtlas.species[activeIdx] : null;

  // 0. Soft Archival Topographic Contours around the HDBSCAN acoustic islands
  const contourLayer = useMemo(() => {
    if (!activeAtlas) return null;
    const rings: { x: number; y: number; r: number; ring: number }[] = [];
    for (const cl of activeAtlas.meta.clusters.slice(0, 24)) {
      const baseR = cl.r || 8;
      rings.push({ x: cl.x, y: cl.y, r: baseR * 1.18, ring: 0 });
      rings.push({ x: cl.x, y: cl.y, r: baseR * 0.72, ring: 1 });
    }
    return new ScatterplotLayer({
      id: "cluster-contours",
      data: rings,
      pickable: false,
      filled: true,
      stroked: true,
      radiusUnits: "common",
      lineWidthUnits: "pixels",
      getPosition: (d: any) => [d.x, d.y],
      getRadius: (d: any) => d.r,
      getFillColor: (d: any) => (d.ring === 0 ? [168, 152, 124, 14] : [184, 58, 36, 7]),
      getLineColor: (d: any) => (d.ring === 0 ? [24, 23, 21, 20] : [184, 58, 36, 22]),
      getLineWidth: 1,
    });
  }, [activeAtlas]);

  // 1. Static/Filtered Base Scatterplot Layer (NEVER re-evaluates all points on hover or zoom!)
  const baseScatterLayer = useMemo(() => {
    if (!activeAtlas) return null;
    const hasSearch = searchHitSet.size > 0;
    const dimmedForSelection = selectedIdx !== null;
    const data = activeLayerEntries
      ? activeAtlas.species.filter((s) => Boolean(activeLayerEntries[String(s.i)]))
      : activeAtlas.species;

    return new ScatterplotLayer<SpeciesRecord>({
      id: "bird-species-base",
      data,
      pickable: true,
      radiusUnits: "pixels",
      radiusMinPixels: 1.9,
      radiusMaxPixels: 9.5,
      stroked: true,
      getLineWidth: (d) => (searchHitSet.has(d.i) ? 1.8 : 0),
      lineWidthUnits: "pixels",
      getLineColor: [251, 249, 244, 245],
      getPosition: (d) => [d.x, d.y],
      getRadius: (d) => {
        if (searchHitSet.has(d.i)) return 6.2;
        if (hasActiveFilters) return visibleMask.has(d.i) ? 0 : 1.5;
        return visibleMask.has(d.i) ? 2.9 : 1.4;
      },
      getFillColor: (d) => {
        const [r, g, b] = getOrderColor(d.ord);
        if (hasSearch) {
          return searchHitSet.has(d.i) ? [184, 58, 36, 245] : [r, g, b, 24];
        }
        if (hasActiveFilters) {
          return visibleMask.has(d.i) ? [0, 0, 0, 0] : [140, 132, 120, 18];
        }
        if (dimmedForSelection) return [r, g, b, 68];
        return [r, g, b, 210];
      },
      updateTriggers: {
        getRadius: [visibleMask, searchHitSet, hasActiveFilters],
        getFillColor: [visibleMask, searchHitSet, dimmedForSelection, hasActiveFilters],
        getLineWidth: [searchHitSet],
      },
      onHover: (info) => {
        if (info.object) {
          setHoveredIdx(info.object.i);
          setHoverPos({ x: info.x, y: info.y });
        } else {
          setHoveredIdx(null);
        }
      },
      onClick: (info) => {
        if (info.object) {
          flyToSpecies(info.object.i, true);
        }
      },
    });
  }, [activeAtlas, activeLayerEntries, visibleMask, searchHitSet, selectedIdx, hasActiveFilters, flyToSpecies]);

  // 1b. Dedicated Foreground Filtered Layer (renders selected orders/families/regions crisply on top)
  const filteredScatterLayer = useMemo(() => {
    if (!activeAtlas || !hasActiveFilters) return null;
    const filteredData = activeAtlas.species.filter((s) => visibleMask.has(s.i));
    if (filteredData.length === 0) return null;
    const hasSearch = searchHitSet.size > 0;
    const dimmedForSelection = selectedIdx !== null;

    return new ScatterplotLayer<SpeciesRecord>({
      id: "bird-species-filtered",
      data: filteredData,
      pickable: true,
      radiusUnits: "pixels",
      radiusMinPixels: 3.5,
      radiusMaxPixels: 10.5,
      stroked: true,
      lineWidthUnits: "pixels",
      getLineWidth: (d) => (searchHitSet.has(d.i) ? 2.0 : 1.0),
      getLineColor: [255, 255, 255, 235],
      getPosition: (d) => [d.x, d.y],
      getRadius: (d) => (searchHitSet.has(d.i) ? 6.5 : 4.6),
      getFillColor: (d) => {
        const [r, g, b] = getOrderColor(d.ord);
        if (hasSearch) {
          return searchHitSet.has(d.i) ? [184, 58, 36, 255] : [r, g, b, 85];
        }
        if (dimmedForSelection) return [r, g, b, 150];
        return [r, g, b, 245];
      },
      updateTriggers: {
        getRadius: [searchHitSet],
        getFillColor: [searchHitSet, dimmedForSelection],
        getLineWidth: [searchHitSet],
      },
      onHover: (info) => {
        if (info.object) {
          setHoveredIdx(info.object.i);
          setHoverPos({ x: info.x, y: info.y });
        } else {
          setHoveredIdx(null);
        }
      },
      onClick: (info) => {
        if (info.object) {
          flyToSpecies(info.object.i, true);
        }
      },
    });
  }, [activeAtlas, hasActiveFilters, visibleMask, searchHitSet, selectedIdx, flyToSpecies]);

  // 2. O(1) Highlight Overlay Layer (only ~12 points: selected + hovered + top-10 neighbors)
  const highlightLayers = useMemo(() => {
    if (!activeAtlas || !activeSpecies) return [];
    const species = activeAtlas.species;

    const arcData = activeSpecies.nn
      .map(([nIdx, sim, isXfam]) => {
        const target = species[nIdx];
        if (!target) return null;
        return {
          source: [activeSpecies.x, activeSpecies.y] as [number, number],
          target: [target.x, target.y] as [number, number],
          sim,
          isXfam,
        };
      })
      .filter(Boolean);

    const lineLayer = new LineLayer({
      id: "neighbor-arcs",
      data: arcData as any[],
      getSourcePosition: (d: any) => d.source,
      getTargetPosition: (d: any) => d.target,
      getColor: (d: any) => (d.isXfam === 1 ? [184, 58, 36, 220] : [37, 78, 112, 155]),
      getWidth: (d: any) => (d.isXfam === 1 ? 2.2 : 1.3),
      widthUnits: "pixels",
      pickable: false,
    });

    const overlayPts: { sp: SpeciesRecord; kind: "selected" | "hovered" | "xfam" | "neighbor" }[] = [];
    for (const [nIdx, , isXfam] of activeSpecies.nn) {
      const nb = species[nIdx];
      if (nb) overlayPts.push({ sp: nb, kind: isXfam === 1 ? "xfam" : "neighbor" });
    }
    if (hoveredIdx !== null && hoveredIdx !== selectedIdx && species[hoveredIdx]) {
      overlayPts.push({ sp: species[hoveredIdx], kind: "hovered" });
    }
    if (selectedIdx !== null && species[selectedIdx]) {
      overlayPts.push({ sp: species[selectedIdx], kind: "selected" });
    }

    const overlayScatter = new ScatterplotLayer({
      id: "bird-species-highlight",
      data: overlayPts,
      pickable: false,
      radiusUnits: "pixels",
      stroked: true,
      lineWidthUnits: "pixels",
      getPosition: (d: any) => [d.sp.x, d.sp.y],
      getRadius: (d: any) =>
        d.kind === "selected" ? 8.5 : d.kind === "hovered" ? 7 : d.kind === "xfam" ? 5.8 : 4.8,
      getFillColor: (d: any) =>
        d.kind === "selected"
          ? [184, 58, 36, 255]
          : d.kind === "xfam"
          ? [217, 119, 6, 240]
          : d.kind === "neighbor"
          ? [37, 78, 112, 235]
          : [24, 23, 21, 235],
      getLineWidth: (d: any) => (d.kind === "selected" ? 2.5 : 1.5),
      getLineColor: [251, 249, 244, 250],
    });

    return [lineLayer, overlayScatter];
  }, [activeAtlas, activeSpecies, selectedIdx, hoveredIdx]);

  // 3. Spatially De-collided Cartographic Cluster Labels (zero overlapping text)
  const clusterTextLayer = useMemo(() => {
    if (!activeAtlas) return null;
    const labelAlpha = Math.max(0, Math.min(240, Math.round((4.5 - viewState.zoom) * 110)));
    const scale = Math.pow(2, viewState.zoom);
    // Generous pixel box separation converted back to world units so labels never collide
    const minWorldX = 195 / scale;
    const minWorldY = 36 / scale;
    const sorted = [...activeAtlas.meta.clusters].sort((a, b) => b.count - a.count);
    const seenLabels = new Set<string>();
    const placed: typeof sorted = [];
    for (const cl of sorted) {
      if (placed.length >= 14) break;
      const key = cl.label.trim().toLowerCase();
      if (seenLabels.has(key)) continue;
      const collides = placed.some(
        (p) => Math.abs(p.x - cl.x) < minWorldX && Math.abs(p.y - cl.y) < minWorldY
      );
      if (collides) continue;
      seenLabels.add(key);
      placed.push(cl);
    }

    return new TextLayer({
      id: "cluster-labels",
      data: placed,
      visible: labelAlpha > 12 && !hasActiveFilters,
      getPosition: (d: any) => [d.x, d.y],
      getText: (d: any) => d.label,
      getSize: (d: any) => Math.max(12, Math.min(15, 10 + Math.log2(d.count + 1) * 0.65)),
      sizeUnits: "pixels",
      getColor: [20, 23, 26, labelAlpha],
      fontFamily: "Helvetica Neue, Helvetica, Arial, sans-serif",
      fontWeight: 600,
      fontSettings: { sdf: true },
      outlineWidth: 4,
      outlineColor: [247, 248, 249, Math.min(255, labelAlpha + 15)],
      background: true,
      getBackgroundColor: [247, 248, 249, Math.round(labelAlpha * 0.78)],
      backgroundPadding: [5, 2, 5, 2],
      pickable: false,
    });
  }, [activeAtlas, viewState.zoom, hasActiveFilters]);

  const layers = useMemo(
    () => [contourLayer, baseScatterLayer, filteredScatterLayer, ...highlightLayers, clusterTextLayer].filter(Boolean),
    [contourLayer, baseScatterLayer, filteredScatterLayer, highlightLayers, clusterTextLayer]
  );

  if (loadErr) {
    return (
      <div className="loading-screen">
        <h1>Atlas of Birdsong</h1>
        <p className="err-msg">{loadErr}</p>
      </div>
    );
  }

  if (!atlas) {
    return (
      <div className="loading-screen">
        <figure className="loading-plate-figure">
          <img
            src="/assets/plate-fallback.jpg"
            alt="Decorative AI-generated watercolor songbird illustration"
            className="loading-plate"
          />
          <figcaption className="loading-plate-caption">
            Decorative illustration (AI-generated) · Species photos inside are real CC recordings &amp; photographs
          </figcaption>
        </figure>
        <h1>Atlas of Birdsong</h1>
        <p>Preparing 8,812-species bioacoustic atlas…</p>
      </div>
    );
  }

  const hoveredSpecies = hoveredIdx !== null ? atlas.species[hoveredIdx] : null;
  const drawerRightBound = selectedIdx !== null ? window.innerWidth - 404 : window.innerWidth - 16;

  return (
    <div className={`atlas-root ${selectedIdx !== null ? "drawer-open" : ""}`}>
      {/* Active View Canvas: Acoustic Map | World Geography | Phylogeny */}
      {activeTab === "acoustic" && (
        <DeckGL
          key="acoustic-deck"
          views={ORTHO_VIEW}
          viewState={viewState as any}
          onViewStateChange={({ viewState: vs }: any) =>
            setViewState({ ...vs, zoom: Math.max(-0.5, Math.min(8, vs.zoom)) })
          }
          controller={{ dragRotate: false, touchRotate: false }}
          layers={layers}
          getCursor={({ isHovering }) => (isHovering ? "pointer" : "grab")}
        />
      )}

      {activeTab === "world" && (
        <WorldMapView
          species={atlas.species}
          visibleMask={visibleMask}
          searchHitSet={searchHitSet}
          selectedIdx={selectedIdx}
          hoveredIdx={hoveredIdx}
          onHover={(idx, pos) => {
            setHoveredIdx(idx);
            if (idx !== null) setHoverPos(pos);
          }}
          onSelectSpecies={(idx, ap) => flyToSpecies(idx, ap ?? true)}
        />
      )}

      {activeTab === "phylogeny" && (
        <PhylogenyView
          species={atlas.species}
          selectedIdx={selectedIdx}
          onSelectSpecies={(idx, ap) => flyToSpecies(idx, ap ?? true)}
          onJumpToOrderOnMap={(ord, tab) => {
            setOrderFilters([ord]);
            setFamilyFilter("ALL");
            setActiveTab(tab);
          }}
          onJumpToFamilyOnMap={(ord, fam, tab) => {
            setOrderFilters([ord]);
            setFamilyFilter(fam);
            setActiveTab(tab);
          }}
        />
      )}

      {activeTab === "report" && (
        <DeepDiveReportView
          onExploreAtlas={() => setActiveTab("acoustic")}
        />
      )}

      {activeTab === "about" && (
        <MethodologyView
          meta={atlas.meta}
          onExploreAtlas={() => setActiveTab("acoustic")}
        />
      )}

      {/* Non-overlapping Responsive Top Chrome Bar */}
      <div className="top-chrome">
        <header className="brand-card">
          <div className="brand-title-row">
            <div className="brand-title-left">
              <Compass size={18} className="brand-icon" />
              <h1>Atlas of Birdsong</h1>
            </div>
            <a
              className="github-stars-pill"
              href="https://github.com/P-Srikanthan/atlas-of-birdsong"
              target="_blank"
              rel="noopener noreferrer"
              aria-label={
                githubStars !== null && githubStars > 0
                  ? `Atlas of Birdsong on GitHub, ${githubStars.toLocaleString()} stars`
                  : "Atlas of Birdsong on GitHub"
              }
              title="View source code and analysis scripts on GitHub"
            >
              <svg className="github-stars-logo" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                <path d="M12 .297a12 12 0 0 0-3.793 23.385c.6.111.82-.261.82-.577v-2.234c-3.338.726-4.043-1.416-4.043-1.416-.546-1.387-1.333-1.756-1.333-1.756-1.09-.745.083-.729.083-.729 1.205.085 1.839 1.237 1.839 1.237 1.07 1.834 2.807 1.304 3.492.997.108-.775.418-1.305.762-1.605-2.665-.303-5.467-1.334-5.467-5.931 0-1.31.469-2.381 1.236-3.221-.124-.303-.535-1.524.117-3.176 0 0 1.008-.323 3.301 1.23a11.52 11.52 0 0 1 3.003-.404c1.018.005 2.042.138 3.003.404 2.291-1.553 3.297-1.23 3.297-1.23.654 1.652.243 2.873.119 3.176.77.84 1.235 1.911 1.235 3.221 0 4.609-2.807 5.625-5.479 5.922.43.372.823 1.102.823 2.222v3.293c0 .319.216.694.825.576A12.001 12.001 0 0 0 12 .297Z" />
              </svg>
              <Star size={11} className="github-stars-star" fill="currentColor" aria-hidden="true" />
              <span>
                {githubStars !== null && githubStars > 0
                  ? githubStars >= 1000
                    ? `${(githubStars / 1000).toFixed(1)}k`
                    : githubStars.toLocaleString()
                  : "GitHub"}
              </span>
            </a>
          </div>
          <div className="brand-sub">
            <span>
              {visibleMask.size.toLocaleString()} / {atlas.meta.speciesCount.toLocaleString()} species
            </span>
            <span>·</span>
            <span>Perch 2.0 ({atlas.meta.audioDim}-D)</span>
          </div>
          <div className="view-switcher" role="tablist" aria-label="Atlas views">
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "acoustic"}
              className={activeTab === "acoustic" ? "active" : ""}
              onClick={() => setActiveTab("acoustic")}
            >
              <Compass size={12} /> Acoustic
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "world"}
              className={activeTab === "world" ? "active" : ""}
              onClick={() => setActiveTab("world")}
            >
              <Globe2 size={12} /> World Map
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "phylogeny"}
              className={activeTab === "phylogeny" ? "active" : ""}
              onClick={() => setActiveTab("phylogeny")}
            >
              <GitBranch size={12} /> Phylogeny
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "about"}
              className={activeTab === "about" ? "active" : ""}
              onClick={() => setActiveTab("about")}
            >
              <BookOpen size={12} /> How It&apos;s Made
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "report"}
              className={activeTab === "report" ? "active" : ""}
              onClick={() => setActiveTab("report")}
            >
              <FileText size={12} /> Deep Dive
            </button>
          </div>
        </header>

        {activeTab !== "report" && (
          <div className="search-dock" ref={searchDockRef}>
          <div className="search-mode-tabs" role="tablist" aria-label="Search modes">
            <button
              type="button"
              role="tab"
              aria-selected={searchMode === "species"}
              className={searchMode === "species" ? "active" : ""}
              onClick={() => {
                setSearchMode("species");
                setSearchHits([]);
                setSearchStatus("");
              }}
            >
              <Search size={13} /> Species
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={searchMode === "sound"}
              className={searchMode === "sound" ? "active" : ""}
              onClick={() => {
                setSearchMode("sound");
                setSearchHits([]);
                setSearchStatus("");
              }}
            >
              <Sparkles size={13} /> Sound
            </button>
          </div>

          <div className="search-input-row">
            <form
              className="search-form"
              onSubmit={(e) => {
                e.preventDefault();
                if (searchMode === "sound") runNeuralSoundSearch(query);
                else if (searchHits.length > 0) flyToSpecies(searchHits[0].index, true);
              }}
            >
              <Search size={15} className="search-icon" />
              <input
                ref={searchInputRef}
                type="text"
                aria-label="Search birds"
                value={query}
                onFocus={() => setShowDropdown(true)}
                onChange={(e) => setQuery(e.target.value)}
                placeholder={
                  searchMode === "species"
                    ? "Search species, scientific name, or family…  (/)"
                    : "Describe a bird sound (e.g. 'deep booming hoot')…"
                }
              />
              {query && (
                <button
                  type="button"
                  className="clear-btn"
                  aria-label="Clear search"
                  onClick={() => {
                    setQuery("");
                    setSearchHits([]);
                    setSearchStatus("");
                  }}
                >
                  <X size={14} />
                </button>
              )}
              {searchMode === "sound" && (
                <button type="submit" className="neural-go-btn">
                  Search
                </button>
              )}
            </form>

            <button
              type="button"
              className={`filter-toggle-btn ${showFilters || hasActiveFilters ? "active" : ""}`}
              onClick={() => setShowFilters((s) => !s)}
              aria-label="Toggle taxonomy and region filters"
              title="Filters"
            >
              <Filter size={15} />
            </button>
          </div>

          {/* Preset Sound Chips */}
          {searchMode === "sound" && !query && (
            <div className="preset-chips">
              {SOUND_PRESETS.map((p) => (
                <button
                  key={p}
                  type="button"
                  className="preset-chip"
                  onClick={() => {
                    setQuery(p);
                    runNeuralSoundSearch(p);
                  }}
                >
                  {p}
                </button>
              ))}
            </div>
          )}

          {/* Active Filter Pills */}
          {hasActiveFilters && !showFilters && (
            <div className="active-filter-pills">
              {orderFilters.map((ord) => (
                <button
                  key={ord}
                  type="button"
                  className="af-pill"
                  onClick={() => toggleOrderFilter(ord)}
                >
                  <span
                    className="tt-dot"
                    style={{ background: rgbToCss(getOrderColor(ord)) }}
                  />
                  {ord} <X size={11} />
                </button>
              ))}
              {orderFilters.length > 1 && (
                <button type="button" className="af-pill" onClick={() => setOrderFilters([])}>
                  Clear orders <X size={11} />
                </button>
              )}
              {familyFilter !== "ALL" && (
                <button type="button" className="af-pill" onClick={() => setFamilyFilter("ALL")}>
                  {familyFilter} <X size={11} />
                </button>
              )}
              {regionFilter !== "ALL" && (
                <button type="button" className="af-pill" onClick={() => setRegionFilter("ALL")}>
                  {regionFilter.replace(/^ebird:/, "")} <X size={11} />
                </button>
              )}
              {xfamOnly && (
                <button type="button" className="af-pill af-gold" onClick={() => setXfamOnly(false)}>
                  Top 15% Cross-Family <X size={11} />
                </button>
              )}
            </div>
          )}

          {/* Filter Panel */}
          {showFilters && (
            <div className="filter-panel">
              <select
                aria-label="Filter by avian order"
                value=""
                onChange={(e) => {
                  const val = e.target.value;
                  if (val === "ALL") {
                    setOrderFilters([]);
                    setFamilyFilter("ALL");
                  } else if (val) {
                    toggleOrderFilter(val);
                  }
                }}
              >
                <option value="">
                  {orderFilters.length === 0
                    ? `All Orders (${atlas.meta.orders.length}) - pick to add`
                    : `${orderFilters.length} Order${orderFilters.length > 1 ? "s" : ""} selected - pick to toggle`}
                </option>
                {orderFilters.length > 0 && <option value="ALL">Clear all orders</option>}
                {atlas.meta.orders.map((o) => (
                  <option key={o} value={o}>
                    {orderFilters.includes(o) ? `✓ ${o}` : o}
                  </option>
                ))}
              </select>

              <select
                aria-label="Filter by bird family"
                value={familyFilter}
                onChange={(e) => setFamilyFilter(e.target.value)}
              >
                <option value="ALL">All Families ({availableFamilies.length})</option>
                {availableFamilies.map(([f, count]) => (
                  <option key={f} value={f}>
                    {f} ({count})
                  </option>
                ))}
              </select>

              <select
                aria-label="Filter by region checklist"
                value={regionFilter}
                onChange={(e) => setRegionFilter(e.target.value)}
              >
                <option value="ALL">All Regions ({atlas.meta.regions.length})</option>
                {atlas.meta.regions.map((r) => (
                  <option key={r} value={r}>
                    {r.replace(/^ebird:/, "")}
                  </option>
                ))}
              </select>

              <div className="filter-footer-row">
                <label className={`xfam-toggle ${xfamOnly ? "checked" : ""}`}>
                  <input
                    type="checkbox"
                    checked={xfamOnly}
                    onChange={(e) => setXfamOnly(e.target.checked)}
                  />
                  <span>Cross-family lookalikes only (top 15%)</span>
                </label>
                {hasActiveFilters && (
                  <button type="button" className="reset-filters-btn" onClick={clearAllFilters}>
                    Reset
                  </button>
                )}
              </div>
            </div>
          )}

          {/* Search Results Dropdown */}
          {showDropdown && (searchHits.length > 0 || searchStatus) && (
            <div className="search-results">
              {searchStatus && (
                <div className="search-status-row">
                  <span>{searchStatus}</span>
                  <button type="button" aria-label="Dismiss results" onClick={() => setShowDropdown(false)}>
                    <X size={13} />
                  </button>
                </div>
              )}
              <div className="search-results-list">
                {searchHits.map((hit) => {
                  const sp = atlas.species[hit.index];
                  if (!sp) return null;
                  return (
                    <button
                      key={hit.index}
                      type="button"
                      className="search-hit-row"
                      onClick={() => flyToSpecies(hit.index, true)}
                    >
                      {sp.img ? (
                        <img src={sp.img} alt={sp.name} className="hit-thumb" />
                      ) : (
                        <div className="hit-thumb hit-thumb-empty" />
                      )}
                      <div className="hit-info">
                        <span className="hit-name">{sp.name}</span>
                        <span className="hit-sub">
                          {sp.fam} · <em>{sp.sci}</em>
                        </span>
                      </div>
                      <span className="hit-score">{(hit.score * 100).toFixed(0)}%</span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
          </div>
        )}
      </div>

      {/* Viewport- and Drawer-Clamped Hover Tooltip */}
      {hoveredSpecies && hoveredIdx !== selectedIdx && (
        <div
          className="hover-tooltip"
          style={{
            left: Math.max(16, Math.min(hoverPos.x + 16, drawerRightBound - 256)),
            top: Math.max(16, Math.min(hoverPos.y - 12, window.innerHeight - 235)),
          }}
        >
          {hoveredSpecies.img && (
            <img src={hoveredSpecies.img} alt={hoveredSpecies.name} className="tt-img" />
          )}
          <div className="tt-body">
            <div className="tt-name">{hoveredSpecies.name}</div>
            <div className="tt-sci">{hoveredSpecies.sci}</div>
            <div className="tt-meta">
              <span
                className="tt-dot"
                style={{ background: rgbToCss(getOrderColor(hoveredSpecies.ord)) }}
              />
              <span>{hoveredSpecies.fam}</span>
            </div>
            <div className="tt-hint">
              <Volume2 size={11} /> Click to listen & explore lookalikes
            </div>
          </div>
        </div>
      )}

      {/* Interactive Collapsible Order Color Legend */}
      {showLegend && (
        <div className="order-legend-popover" role="region" aria-label="Avian order color legend">
          <div className="legend-header">
            <span>
              Avian Orders ({orderFilters.length > 0 ? `${orderFilters.length} selected` : "multi-select"})
            </span>
            <div className="legend-header-actions">
              {orderFilters.length > 0 && (
                <button
                  type="button"
                  className="legend-clear-btn"
                  onClick={() => {
                    setOrderFilters([]);
                    setFamilyFilter("ALL");
                  }}
                >
                  Clear
                </button>
              )}
              <button type="button" onClick={() => setShowLegend(false)} aria-label="Close legend">
                <X size={13} />
              </button>
            </div>
          </div>
          <div className="legend-grid">
            {orderStats.map(([ord, cnt]) => {
              const active = orderFilters.includes(ord);
              return (
                <button
                  key={ord}
                  type="button"
                  className={`legend-order-btn ${active ? "active" : ""}`}
                  onClick={() => toggleOrderFilter(ord)}
                >
                  <span
                    className="tt-dot"
                    style={{ background: rgbToCss(getOrderColor(ord)) }}
                  />
                  <span className="lo-name">{ord}</span>
                  <span className="lo-cnt">{cnt.toLocaleString()}</span>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Quick "How to Use" Popover */}
      {showGuide && activeTab !== "about" && activeTab !== "report" && (
        <div className="guide-popover" role="region" aria-label="How to use the Atlas of Birdsong">
          <div className="legend-header">
            <span>How to Use the Atlas</span>
            <button type="button" onClick={() => setShowGuide(false)} aria-label="Close guide">
              <X size={13} />
            </button>
          </div>
          <ul className="guide-list">
            <li>
              <strong>Explore the map:</strong> Drag to pan across 8,812 species arranged by Perch 2.0 acoustic similarity; scroll or use <code>+ / -</code> to zoom.
            </li>
            <li>
              <strong>Listen &amp; compare:</strong> Click any dot to play its spectrogram and inspect its closest <strong>Audio</strong> lookalikes (same-family &amp; cross-family) or <strong>Visual</strong> (BioCLIP 2) neighbors.
            </li>
            <li>
              <strong>Search by name or sound:</strong> Use <strong>Species</strong> to find a bird or family (shortcut <code>/</code>), or switch to <strong>Sound</strong> to describe a call in plain English (e.g. &ldquo;deep booming hoot&rdquo;).
            </li>
            <li>
              <strong>Switch vocal layers:</strong> Toggle <strong>All</strong>, <strong>Songs</strong>, or <strong>Calls</strong> below to see how songs and calls reshape neighborhoods.
            </li>
            <li>
              <strong>Discover &amp; dive deeper:</strong> Try <strong>Surprise Me</strong> (<code>R</code>) or <strong>Convergent Lookalike</strong>, or switch to <strong>World Map</strong>, <strong>Phylogeny</strong>, and <strong>Deep Dive</strong> above.
            </li>
          </ul>
        </div>
      )}

      {/* Bottom-Left Discovery & Map Controls */}
      {activeTab !== "about" && activeTab !== "report" && (
        <div className="discovery-bar">
        <div className="vocal-layer-group" role="tablist" aria-label="Vocalization layer">
          <button
            type="button"
            role="tab"
            aria-selected={vocalLayer === "all"}
            className={vocalLayer === "all" ? "active" : ""}
            onClick={() => setVocalLayer("all")}
            title="All vocalizations combined"
          >
            All
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={vocalLayer === "song"}
            className={vocalLayer === "song" ? "active" : ""}
            onClick={() => setVocalLayer("song")}
            title="Songs-only Perch 2.0 embedding space"
          >
            Songs
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={vocalLayer === "call"}
            className={vocalLayer === "call" ? "active" : ""}
            onClick={() => setVocalLayer("call")}
            title="Calls-only Perch 2.0 embedding space"
          >
            Calls
          </button>
        </div>
        {loadingLayer && <span className="layer-loading-pill">Loading…</span>}
        <button type="button" className="disc-btn" onClick={surpriseMe} title="Random bird (R)">
          <Shuffle size={14} /> Surprise Me
        </button>
        <button type="button" className="disc-btn disc-gold" onClick={jumpTopConvergent}>
          <Sparkles size={14} /> Convergent Lookalike
        </button>
        <button
          type="button"
          className={`disc-btn ${showLegend ? "disc-gold" : ""}`}
          onClick={() => {
            setShowLegend((v) => !v);
            setShowGuide(false);
          }}
          title="Avian Order Color Legend"
        >
          <Layers size={14} /> Orders
        </button>
        <button
          type="button"
          className={`disc-btn ${showGuide ? "disc-gold" : ""}`}
          onClick={() => {
            setShowGuide((v) => !v);
            setShowLegend(false);
          }}
          title="How to use the Atlas"
        >
          <HelpCircle size={14} /> How to use
        </button>
        <div className="zoom-group">
          <button type="button" className="disc-icon-btn" onClick={() => stepZoom(0.8)} aria-label="Zoom in" title="Zoom in">
            <Plus size={14} />
          </button>
          <button type="button" className="disc-icon-btn" onClick={() => stepZoom(-0.8)} aria-label="Zoom out" title="Zoom out">
            <Minus size={14} />
          </button>
          <button type="button" className="disc-icon-btn" onClick={resetView} aria-label="Reset map view" title="Reset view">
            <RotateCcw size={13} />
          </button>
        </div>
      </div>
      )}

      {/* Arc Legend Pill (Bottom-Right when drawer closed) */}
      {selectedIdx === null && activeTab !== "about" && activeTab !== "report" && (
        <div className="arc-legend">
          <span className="legend-item">
            <span className="leg-line leg-gold" /> Cross-family lookalike
          </span>
          <span className="legend-item">
            <span className="leg-line leg-cyan" /> Same-family neighbor
          </span>
        </div>
      )}

      {/* Right-Hand Field-Guide Drawer */}
      {selectedIdx !== null && activeAtlas && activeAtlas.species[selectedIdx] && (
        <SpeciesDrawer
          species={activeAtlas.species[selectedIdx]}
          allSpecies={activeAtlas.species}
          photoDim={activeAtlas.meta.photoDim}
          autoPlay={autoPlayNext}
          canGoBack={historyStack.length > 0}
          onGoBack={goBackSpecies}
          onSelectSpecies={(idx, autoPlay) => flyToSpecies(idx, autoPlay ?? true)}
          onFilterOrder={(ord) => {
            setOrderFilters([ord]);
            setFamilyFilter("ALL");
          }}
          onFilterFamily={(fam) => setFamilyFilter(fam)}
          onFilterRegion={(reg) => setRegionFilter(reg)}
          onOpenWorldMap={() => setActiveTab("world")}
          onClose={() => setSelectedIdx(null)}
        />
      )}
    </div>
  );
}
