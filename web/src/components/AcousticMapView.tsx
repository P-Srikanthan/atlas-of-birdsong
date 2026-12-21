import React, { useMemo } from "react";
import DeckGL from "@deck.gl/react";
import { OrthographicView } from "@deck.gl/core";
import { ScatterplotLayer, LineLayer, TextLayer } from "@deck.gl/layers";
import { AtlasPayload, SpeciesRecord, VocalLayerOverlay } from "../types";
import { getOrderColor } from "../colors";

export interface OrthoViewState {
  target: [number, number, number];
  zoom: number;
  transitionDuration?: number;
  transitionInterpolator?: any;
}

interface Props {
  activeAtlas: AtlasPayload;
  activeLayerEntries: VocalLayerOverlay["entries"] | null | undefined;
  viewState: OrthoViewState;
  onViewStateChange: (vs: OrthoViewState) => void;
  visibleMask: Set<number>;
  searchHitSet: Set<number>;
  hasActiveFilters: boolean;
  selectedIdx: number | null;
  hoveredIdx: number | null;
  pickingRadius?: number;
  onHover: (idx: number | null, pos: { x: number; y: number }) => void;
  onSelectSpecies: (idx: number) => void;
}

export const AcousticMapView: React.FC<Props> = ({
  activeAtlas,
  activeLayerEntries,
  viewState,
  onViewStateChange,
  visibleMask,
  searchHitSet,
  hasActiveFilters,
  selectedIdx,
  hoveredIdx,
  pickingRadius = 4,
  onHover,
  onSelectSpecies,
}) => {
  // Fresh view instance per mount so deck.gl never reuses finalized state across tab switches
  const orthoView = useMemo(() => new OrthographicView({ id: "ortho" }), []);

  const activeIdx = selectedIdx ?? hoveredIdx;
  const activeSpecies = activeIdx !== null ? activeAtlas.species[activeIdx] : null;

  // 0. Soft Archival Topographic Contours around the HDBSCAN acoustic islands
  const contourLayer = useMemo(() => {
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

  // 1. Static/Filtered Base Scatterplot Layer
  const baseScatterLayer = useMemo(() => {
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
          onHover(info.object.i, { x: info.x, y: info.y });
        } else {
          onHover(null, { x: 0, y: 0 });
        }
      },
      onClick: (info) => {
        if (info.object) {
          onSelectSpecies(info.object.i);
        }
      },
    });
  }, [activeAtlas, activeLayerEntries, visibleMask, searchHitSet, selectedIdx, hasActiveFilters, onHover, onSelectSpecies]);

  // 1b. Dedicated Foreground Filtered Layer
  const filteredScatterLayer = useMemo(() => {
    if (!hasActiveFilters) return null;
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
          onHover(info.object.i, { x: info.x, y: info.y });
        } else {
          onHover(null, { x: 0, y: 0 });
        }
      },
      onClick: (info) => {
        if (info.object) {
          onSelectSpecies(info.object.i);
        }
      },
    });
  }, [activeAtlas, hasActiveFilters, visibleMask, searchHitSet, selectedIdx, onHover, onSelectSpecies]);

  // 2. O(1) Highlight Overlay Layer
  const highlightLayers = useMemo(() => {
    if (!activeSpecies) return [];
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

  // 3. Spatially De-collided Cartographic Cluster Labels
  const clusterTextLayer = useMemo(() => {
    const labelAlpha = Math.max(0, Math.min(240, Math.round((4.5 - viewState.zoom) * 110)));
    const scale = Math.pow(2, viewState.zoom);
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
    () =>
      [contourLayer, baseScatterLayer, filteredScatterLayer, ...highlightLayers, clusterTextLayer].filter(
        Boolean
      ),
    [contourLayer, baseScatterLayer, filteredScatterLayer, highlightLayers, clusterTextLayer]
  );

  return (
    <div className="acoustic-map-wrap">
      <DeckGL
        views={orthoView}
        viewState={viewState as any}
        onViewStateChange={({ viewState: vs }: any) =>
          onViewStateChange({ ...vs, zoom: Math.max(-0.5, Math.min(8, vs.zoom)) })
        }
        controller={{ dragRotate: false, touchRotate: false }}
        layers={layers}
        pickingRadius={pickingRadius}
        getCursor={({ isHovering }) => (isHovering ? "pointer" : "grab")}
      />
    </div>
  );
};
