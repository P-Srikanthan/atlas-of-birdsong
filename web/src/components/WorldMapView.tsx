import React, { useEffect, useMemo, useState } from "react";
import DeckGL from "@deck.gl/react";
import { MapView, FlyToInterpolator } from "@deck.gl/core";
import { ArcLayer, BitmapLayer, ScatterplotLayer } from "@deck.gl/layers";
import { TileLayer } from "@deck.gl/geo-layers";
import { Globe2 } from "lucide-react";
import { SpeciesRecord } from "../types";
import { getOrderColor } from "../colors";

const REGION_PRESETS = [
  { label: "Global", lon: 15, lat: 16, zoom: 1.5 },
  { label: "Americas", lon: -78, lat: 12, zoom: 2.3 },
  { label: "Europe & Africa", lon: 18, lat: 15, zoom: 2.5 },
  { label: "Asia & India", lon: 88, lat: 22, zoom: 2.8 },
  { label: "Australasia", lon: 135, lat: -22, zoom: 3.1 },
];

interface Props {
  species: SpeciesRecord[];
  visibleMask: Set<number>;
  searchHitSet: Set<number>;
  selectedIdx: number | null;
  hoveredIdx: number | null;
  pickingRadius?: number;
  onHover: (idx: number | null, pos: { x: number; y: number }) => void;
  onSelectSpecies: (idx: number, autoPlay?: boolean) => void;
}

function getTileBounds(tile: any): [number, number, number, number] | null {
  if (!tile) return null;
  if (tile.bbox && typeof tile.bbox.west === "number") {
    return [tile.bbox.west, tile.bbox.south, tile.bbox.east, tile.bbox.north];
  }
  if (Array.isArray(tile.boundingBox) && tile.boundingBox.length === 2) {
    return [
      tile.boundingBox[0][0],
      tile.boundingBox[0][1],
      tile.boundingBox[1][0],
      tile.boundingBox[1][1],
    ];
  }
  return null;
}

export const WorldMapView: React.FC<Props> = ({
  species,
  visibleMask,
  searchHitSet,
  selectedIdx,
  hoveredIdx,
  pickingRadius = 4,
  onHover,
  onSelectSpecies,
}) => {
  const worldView = useMemo(() => new MapView({ id: "world-map", repeat: true }), []);
  const [viewState, setViewState] = useState<any>({
    longitude: 15,
    latitude: 16,
    zoom: 1.6,
    pitch: 15,
    bearing: 0,
  });
  const [showInatRange, setShowInatRange] = useState(true);
  const [mapStyle, setMapStyle] = useState<"atlas" | "satellite">("atlas");

  const selectedSpecies = selectedIdx !== null ? species[selectedIdx] : null;
  const activeIdx = selectedIdx ?? hoveredIdx;
  const activeSpecies = activeIdx !== null ? species[activeIdx] : null;

  // Gently fly to newly selected bird's geographic coordinate
  useEffect(() => {
    if (selectedSpecies && selectedSpecies.lat != null && selectedSpecies.lon != null) {
      setViewState((prev: any) => ({
        ...prev,
        longitude: selectedSpecies.lon,
        latitude: selectedSpecies.lat,
        zoom: Math.max(prev.zoom, 3.0),
        transitionDuration: 700,
        transitionInterpolator: new FlyToInterpolator(),
      }));
    }
  }, [selectedSpecies?.i]);

  const geoSpecies = useMemo(
    () => species.filter((s) => s.geoExact && s.lat != null && s.lon != null),
    [species]
  );

  // Archival light cartographic basemap or Esri World Imagery Satellite
  const baseTiles = useMemo(
    () =>
      new TileLayer({
        id: mapStyle === "satellite" ? "esri-satellite-basemap" : "esri-light-basemap",
        data:
          mapStyle === "satellite"
            ? "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
            : "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        minZoom: 0,
        maxZoom: 16,
        tileSize: 256,
        renderSubLayers: (props: any) => {
          if (!props.data) return null;
          const bounds = getTileBounds(props.tile);
          if (!bounds) return null;
          return new BitmapLayer(props, {
            data: undefined,
            image: props.data,
            bounds,
          });
        },
      }),
    [mapStyle]
  );

  // Crisp IUCN / BirdLife-style vector range polygons + sighting points from iNaturalist
  const inatRangeLayers = useMemo(() => {
    if (!showInatRange || !selectedSpecies?.inat) return [];
    const tid = selectedSpecies.inat;
    const makeTile = (id: string, url: string, opacity: number) =>
      new TileLayer({
        id,
        data: url,
        minZoom: 0,
        maxZoom: 14,
        tileSize: 256,
        opacity,
        renderSubLayers: (props: any) => {
          if (!props.data) return null;
          const bounds = getTileBounds(props.tile);
          if (!bounds) return null;
          return new BitmapLayer(props, {
            data: undefined,
            image: props.data,
            bounds,
          });
        },
      });

    return [
      makeTile(
        `inat-polygon-${tid}`,
        `https://api.inaturalist.org/v1/taxon_ranges/${tid}/{z}/{x}/{y}.png?color=%23b83a24`,
        0.52
      ),
      makeTile(
        `inat-points-${tid}`,
        `https://api.inaturalist.org/v1/points/{z}/{x}/{y}.png?taxon_id=${tid}&color=%23d97706`,
        0.78
      ),
    ];
  }, [showInatRange, selectedSpecies?.inat]);

  // All geocoded species plotted at their median recording coordinates
  const geoScatter = useMemo(() => {
    const hasSearch = searchHitSet.size > 0;
    const dimmed = selectedIdx !== null;
    return new ScatterplotLayer<SpeciesRecord>({
      id: "geo-species-scatter",
      data: geoSpecies,
      pickable: true,
      radiusUnits: "pixels",
      radiusMinPixels: 2.2,
      radiusMaxPixels: 9,
      getPosition: (d) => [d.lon!, d.lat!],
      getRadius: (d) => {
        if (searchHitSet.has(d.i)) return 6.2;
        return visibleMask.has(d.i) ? (d.geoExact ? 3.2 : 2.2) : 1.4;
      },
      getFillColor: (d) => {
        const [r, g, b] = getOrderColor(d.ord);
        if (hasSearch) return searchHitSet.has(d.i) ? [184, 58, 36, 245] : [r, g, b, 24];
        if (!visibleMask.has(d.i)) return [120, 113, 102, 22];
        if (dimmed) return [r, g, b, 75];
        return [r, g, b, d.geoExact ? 215 : 135];
      },
      updateTriggers: {
        getRadius: [visibleMask, searchHitSet],
        getFillColor: [visibleMask, searchHitSet, dimmed],
      },
      onHover: (info) => {
        if (info.object) onHover(info.object.i, { x: info.x, y: info.y });
        else onHover(null, { x: 0, y: 0 });
      },
      onClick: (info) => {
        if (info.object) onSelectSpecies(info.object.i, true);
      },
    });
  }, [geoSpecies, visibleMask, searchHitSet, selectedIdx, onHover, onSelectSpecies]);

  // Great-circle 3D ArcLayer connecting the active bird across continents to its top-10 acoustic lookalikes
  const crossContinentArcs = useMemo(() => {
    if (!activeSpecies || activeSpecies.lat == null || activeSpecies.lon == null) return [];
    const arcs = activeSpecies.nn
      .map(([nIdx, sim, isXfam]) => {
        const nb = species[nIdx];
        if (!nb || nb.lat == null || nb.lon == null) return null;
        return {
          source: [activeSpecies.lon!, activeSpecies.lat!] as [number, number],
          target: [nb.lon, nb.lat] as [number, number],
          sim,
          isXfam,
          nb,
        };
      })
      .filter(Boolean) as any[];

    const arcLayer = new ArcLayer({
      id: "geo-lookalike-arcs",
      data: arcs,
      greatCircle: true,
      getSourcePosition: (d: any) => d.source,
      getTargetPosition: (d: any) => d.target,
      getSourceColor: (d: any) =>
        d.isXfam === 1 ? [184, 58, 36, 235] : [37, 78, 112, 185],
      getTargetColor: (d: any) =>
        d.isXfam === 1 ? [217, 119, 6, 215] : [58, 124, 165, 160],
      getWidth: (d: any) => (d.isXfam === 1 ? 2.5 : 1.5),
      widthUnits: "pixels",
      pickable: false,
    });

    const pts = [
      ...arcs.map((a) => ({ sp: a.nb, kind: a.isXfam === 1 ? "xfam" : "nb" })),
      { sp: activeSpecies, kind: "selected" },
    ];
    const hiScatter = new ScatterplotLayer({
      id: "geo-highlight-pts",
      data: pts,
      pickable: false,
      radiusUnits: "pixels",
      stroked: true,
      lineWidthUnits: "pixels",
      getPosition: (d: any) => [d.sp.lon, d.sp.lat],
      getRadius: (d: any) => (d.kind === "selected" ? 8 : 5.2),
      getFillColor: (d: any) =>
        d.kind === "selected"
          ? [184, 58, 36, 255]
          : d.kind === "xfam"
          ? [217, 119, 6, 240]
          : [37, 78, 112, 235],
      getLineWidth: (d: any) => (d.kind === "selected" ? 2.2 : 1.4),
      getLineColor: [251, 249, 244, 245],
    });

    return [arcLayer, hiScatter];
  }, [activeSpecies, species]);

  const layers = useMemo(
    () => [baseTiles, ...inatRangeLayers, geoScatter, ...crossContinentArcs].filter(Boolean),
    [baseTiles, inatRangeLayers, geoScatter, crossContinentArcs]
  );

  return (
    <div className="world-map-wrap">
      <DeckGL
        views={worldView}
        viewState={viewState}
        onViewStateChange={({ viewState: vs }: any) => setViewState(vs)}
        controller={true}
        layers={layers}
        pickingRadius={pickingRadius}
        getCursor={({ isHovering }) => (isHovering ? "pointer" : "grab")}
      />

      {/* Quick Continent Jump & iNat Range Toggle */}
      <div className="geo-controls-bar">
        <div className="geo-presets">
          <Globe2 size={14} className="brand-icon" />
          {REGION_PRESETS.map((p) => (
            <button
              key={p.label}
              type="button"
              className="geo-preset-btn"
              onClick={() =>
                setViewState((prev: any) => ({
                  ...prev,
                  longitude: p.lon,
                  latitude: p.lat,
                  zoom: p.zoom,
                  transitionDuration: 600,
                  transitionInterpolator: new FlyToInterpolator(),
                }))
              }
            >
              {p.label}
            </button>
          ))}
        </div>
        <div className="geo-style-toggle">
          <button
            type="button"
            className={`geo-preset-btn ${mapStyle === "atlas" ? "active" : ""}`}
            onClick={() => setMapStyle("atlas")}
          >
            Atlas
          </button>
          <button
            type="button"
            className={`geo-preset-btn ${mapStyle === "satellite" ? "active" : ""}`}
            onClick={() => setMapStyle("satellite")}
          >
            Satellite
          </button>
        </div>
        {selectedSpecies?.inat && (
          <label className="geo-range-toggle">
            <input
              type="checkbox"
              checked={showInatRange}
              onChange={(e) => setShowInatRange(e.target.checked)}
            />
            <span>iNaturalist range ({selectedSpecies.name})</span>
          </label>
        )}
      </div>
    </div>
  );
};
