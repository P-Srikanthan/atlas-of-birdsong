import React, { useEffect, useState } from "react";
import { X, Sparkles, Eye, Volume2, ArrowUpRight, ArrowLeft, Globe2, GitBranch } from "lucide-react";
import { SpeciesRecord } from "../types";
import { getOrderColor, rgbToCss } from "../colors";
import { cleanMidWordTruncation, formatLicense, formatRegionLabel, isRawGeoRegion } from "../formatters";
import { SpectrogramPlayer } from "./SpectrogramPlayer";
import { embeddingStore } from "../embeddings";

interface Props {
  species: SpeciesRecord;
  allSpecies: SpeciesRecord[];
  photoDim: number;
  autoPlay: boolean;
  canGoBack: boolean;
  onGoBack: () => void;
  onSelectSpecies: (idx: number, autoPlay?: boolean) => void;
  onFilterOrder: (order: string) => void;
  onFilterFamily: (family: string) => void;
  onFilterRegion: (region: string) => void;
  onOpenWorldMap: () => void;
  onClose: () => void;
}

function getEvoRelation(a: SpeciesRecord, b: SpeciesRecord): { label: string; tone: "order" | "family" | "genus" | "same" } {
  const gA = (a.sci || "").split(" ")[0];
  const gB = (b.sci || "").split(" ")[0];
  if (a.ord && b.ord && a.ord !== b.ord) return { label: "Diff Order", tone: "order" };
  if (a.famSci && b.famSci && a.famSci !== b.famSci) return { label: "Cross-family", tone: "family" };
  if (gA && gB && gA === gB) return { label: "Same genus", tone: "genus" };
  return { label: "Same family", tone: "same" };
}

export const SpeciesDrawer: React.FC<Props> = ({
  species,
  allSpecies,
  photoDim,
  autoPlay,
  canGoBack,
  onGoBack,
  onSelectSpecies,
  onFilterOrder,
  onFilterFamily,
  onFilterRegion,
  onOpenWorldMap,
  onClose,
}) => {
  const [tab, setTab] = useState<"acoustic" | "visual">("acoustic");
  const [visualNeighbors, setVisualNeighbors] = useState<{ index: number; score: number }[] | null>(
    null
  );
  const [loadingVisual, setLoadingVisual] = useState(false);
  const [vocExpanded, setVocExpanded] = useState(false);
  const [sheetExpanded, setSheetExpanded] = useState(false);

  // Reset expand state on species change
  useEffect(() => {
    setVocExpanded(false);
  }, [species.i]);

  // Reset to acoustic tab if newly selected bird lacks a BioCLIP-2 photo embedding
  useEffect(() => {
    if (!species.hasPhoto && tab === "visual") {
      setTab("acoustic");
    }
  }, [species.i, species.hasPhoto, tab]);

  // Cancellable BioCLIP-2 visual neighbor lookup (prevents stale overwrite on rapid clicks)
  useEffect(() => {
    let cancelled = false;
    setVisualNeighbors(null);
    if (tab === "visual" && species.hasPhoto) {
      setLoadingVisual(true);
      embeddingStore
        .searchVisuallySimilarToSpecies(species.i, photoDim, 10)
        .then((res) => {
          if (!cancelled) setVisualNeighbors(res);
        })
        .catch(() => {
          if (!cancelled) setVisualNeighbors([]);
        })
        .finally(() => {
          if (!cancelled) setLoadingVisual(false);
        });
    } else {
      setLoadingVisual(false);
    }
    return () => {
      cancelled = true;
    };
  }, [species.i, species.hasPhoto, tab, photoDim]);

  const orderColor = getOrderColor(species.ord);
  const xfamCount = species.nn.filter((n) => n[2] === 1).length;
  const displayRegions = species.reg.filter((r) => !isRawGeoRegion(r)).slice(0, 6);
  const cleanedVoc = species.voc ? cleanMidWordTruncation(species.voc) : "";
  const vocIsLong = cleanedVoc.length > 170;
  const vocPreview = (() => {
    if (!vocIsLong || vocExpanded) return cleanedVoc;
    const cut = cleanedVoc.slice(0, 165);
    const lastSpace = cut.lastIndexOf(" ");
    const safe = lastSpace > 90 ? cut.slice(0, lastSpace) : cut;
    return `${safe.replace(/[,;:\-]+$/, "")}...`;
  })();
  const formattedImgLic = formatLicense(species.imgLic);

  return (
    <aside
      className={`drawer ${sheetExpanded ? "sheet-expanded" : ""}`}
      aria-label={`Field guide for ${species.name}`}
    >
      <button
        type="button"
        className="drawer-sheet-handle"
        onClick={() => setSheetExpanded((v) => !v)}
        aria-label={sheetExpanded ? "Collapse field guide sheet" : "Expand field guide sheet"}
      >
        <span className="drawer-handle-pill" aria-hidden="true" />
      </button>
      <div className="drawer-header">
        <div className="drawer-title-group">
          {canGoBack && (
            <button
              type="button"
              className="icon-close-btn"
              onClick={onGoBack}
              aria-label="Back to previous species"
              title="Back to previous species"
            >
              <ArrowLeft size={15} />
            </button>
          )}
          <button
            type="button"
            className="order-pill"
            onClick={() => onFilterOrder(species.ord)}
            title={`Filter map to ${species.ord}`}
          >
            <span className="tt-dot" style={{ background: rgbToCss(orderColor) }} />
            <span>{species.ord}</span>
          </button>
          <span className="header-sep">/</span>
          <button
            type="button"
            className="family-label-btn"
            onClick={() => onFilterFamily(species.fam)}
            title={`Filter map to ${species.fam}`}
          >
            {species.fam}
          </button>
        </div>
        <button
          type="button"
          className="icon-close-btn"
          onClick={onClose}
          aria-label="Close field guide"
          title="Close (Esc)"
        >
          <X size={16} />
        </button>
      </div>

      <div className="drawer-scroll">
        {/* Specimen Plate + Editorial Caption */}
        <figure className="specimen-plate">
          <div className="photo-frame">
            {species.img ? (
              <img src={species.img} alt={species.name} className="bird-photo" loading="lazy" />
            ) : (
              <div className="bird-photo-placeholder">
                <span className="placeholder-swatch" style={{ background: rgbToCss(orderColor) }} />
                <span className="placeholder-sci">{species.sci}</span>
                <span className="placeholder-note">No CC photograph on file</span>
              </div>
            )}
          </div>
          <figcaption className="specimen-caption">
            <div className="specimen-heading">
              <h2>{species.name}</h2>
              <p className="sci-name">{species.sci}</p>
            </div>
            {species.imgAttr && (
              <div className="photo-credit-bar">
                <span>{species.imgAttr}</span>
                {formattedImgLic && <span className="spec-lic">{formattedImgLic}</span>}
              </div>
            )}
          </figcaption>
        </figure>

        {/* Audio & Live Spectrogram */}
        <section className="drawer-section">
          <div className="section-label">
            <Volume2 size={14} />
            <span>Representative Vocalization · Perch 2.0</span>
          </div>
          <SpectrogramPlayer
            url={species.aud}
            startSec={species.audStart}
            attribution={species.audAttr}
            license={species.audLic}
            autoPlay={autoPlay}
          />
        </section>

        {/* Taxonomic Lineage */}
        <div className="lineage-bar">
          <GitBranch size={13} className="lineage-icon" />
          <span>{species.ord}</span>
          <span className="lin-sep">›</span>
          <span>{species.famSci || species.fam}</span>
          <span className="lin-sep">›</span>
          <em>{(species.sci || "").split(" ")[0]}</em>
          {species.cnt && (
            <>
              <span className="lin-sep">·</span>
              <span className="lin-cnt">{species.cnt}</span>
            </>
          )}
        </div>

        {/* Mini Global Range Map (Archival Light Basemap + Live iNaturalist Range) */}
        {species.inat && (
          <section className="drawer-section">
            <div className="section-label-row">
              <div className="section-label">
                <Globe2 size={14} />
                <span>Global Range · iNaturalist</span>
              </div>
              <button type="button" className="mini-map-expand-btn" onClick={onOpenWorldMap}>
                Open World Map →
              </button>
            </div>
            <button
              type="button"
              className="mini-range-card"
              onClick={onOpenWorldMap}
              title="Open interactive World Map view"
            >
              <img
                src="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/0/0/0"
                alt="World basemap"
                className="mini-range-base"
              />
              <img
                src={`https://api.inaturalist.org/v1/taxon_ranges/${species.inat}/0/0/0.png?color=%23b83a24`}
                alt={`${species.name} range polygon`}
                className="mini-range-heat"
                onError={(e) => { (e.currentTarget as HTMLImageElement).style.display = "none"; }}
              />
              <img
                src={`https://api.inaturalist.org/v1/points/0/0/0.png?taxon_id=${species.inat}&color=%23d97706`}
                alt={`${species.name} global sightings`}
                className="mini-range-heat"
              />
            </button>
          </section>
        )}

        {/* Vocalization Notes */}
        {cleanedVoc && (
          <section className="drawer-section">
            <div className="section-label">
              <span>Field Vocalization Notes</span>
            </div>
            <p className="voc-text">{vocPreview}</p>
            {vocIsLong && (
              <button
                type="button"
                className="voc-expand-btn"
                onClick={() => setVocExpanded((v) => !v)}
              >
                {vocExpanded ? "Show less" : "Show more"}
              </button>
            )}
          </section>
        )}

        {/* Clickable Regional Checklist Chips */}
        {displayRegions.length > 0 && (
          <div className="region-chips">
            {displayRegions.map((r) => {
              const label = formatRegionLabel(r);
              return (
                <button
                  key={r}
                  type="button"
                  className="region-chip"
                  onClick={() => onFilterRegion(r)}
                  title={`Filter map to checklist ${label}`}
                >
                  {label}
                </button>
              );
            })}
          </div>
        )}

        {/* Neighbor Tabs & List */}
        <section className="drawer-section">
          <div className="neighbor-tabs" role="tablist" aria-label="Similar species views">
            <button
              type="button"
              role="tab"
              aria-selected={tab === "acoustic"}
              className={`ntab ${tab === "acoustic" ? "active" : ""}`}
              onClick={() => setTab("acoustic")}
            >
              <Sparkles size={13} />
              <span>Acoustic ({species.nn.length})</span>
              {xfamCount > 0 && <span className="xfam-mini-badge">{xfamCount} X-Fam</span>}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "visual"}
              className={`ntab ${tab === "visual" ? "active" : ""}`}
              onClick={() => setTab("visual")}
              disabled={!species.hasPhoto}
            >
              <Eye size={13} />
              <span>Visual (BioCLIP-2)</span>
            </button>
          </div>

          {tab === "acoustic" ? (
            <div className="neighbor-list">
              {species.nn.map(([nIdx, sim, isXfam]) => {
                const nb = allSpecies[nIdx];
                if (!nb) return null;
                const evo = getEvoRelation(species, nb);
                return (
                  <button
                    key={nIdx}
                    type="button"
                    className={`neighbor-row ${isXfam ? "is-xfam" : ""}`}
                    onClick={() => onSelectSpecies(nIdx, true)}
                  >
                    {nb.img ? (
                      <img src={nb.img} alt={nb.name} className="nb-thumb" loading="lazy" />
                    ) : (
                      <div className="nb-thumb nb-thumb-empty" aria-hidden="true" />
                    )}
                    <div className="nb-info">
                      <div className="nb-name-row">
                        <span className="nb-name">{nb.name}</span>
                        {(evo.tone === "order" || evo.tone === "family") && (
                          <span
                            className={`xfam-pill ${evo.tone === "order" ? "evo-order" : ""}`}
                            title={
                              evo.tone === "order"
                                ? "Different Avian Order - deep evolutionary convergence"
                                : "Different Bird Family - convergent vocalization"
                            }
                          >
                            {evo.label}
                          </span>
                        )}
                      </div>
                      <div className="nb-meta">
                        <span>{nb.fam}</span>
                        {nb.cnt && (
                          <>
                            <span className="nb-dot">·</span>
                            <span>{nb.cnt}</span>
                          </>
                        )}
                      </div>
                    </div>
                    <div className="nb-score">
                      <span>{(sim * 100).toFixed(1)}%</span>
                      <ArrowUpRight size={13} />
                    </div>
                  </button>
                );
              })}
            </div>
          ) : (
            <div className="neighbor-list">
              {loadingVisual && <div className="nb-status">Computing BioCLIP-2 similarity…</div>}
              {!loadingVisual && visualNeighbors && visualNeighbors.length === 0 && (
                <div className="nb-status">No BioCLIP-2 visual embedding available.</div>
              )}
              {!loadingVisual &&
                visualNeighbors?.map(({ index: nIdx, score }) => {
                  const nb = allSpecies[nIdx];
                  if (!nb) return null;
                  const isXfam = nb.famSci && species.famSci && nb.famSci !== species.famSci;
                  return (
                    <button
                      key={nIdx}
                      type="button"
                      className="neighbor-row"
                      onClick={() => onSelectSpecies(nIdx, false)}
                    >
                      {nb.img ? (
                        <img src={nb.img} alt={nb.name} className="nb-thumb" loading="lazy" />
                      ) : (
                        <div className="nb-thumb nb-thumb-empty" aria-hidden="true" />
                      )}
                      <div className="nb-info">
                        <div className="nb-name-row">
                          <span className="nb-name">{nb.name}</span>
                          {isXfam && <span className="xfam-pill">Cross-family</span>}
                        </div>
                        <div className="nb-meta">
                          <span>{nb.fam}</span>
                          <span className="nb-dot">·</span>
                          <span className="nb-sci">{nb.sci}</span>
                        </div>
                      </div>
                      <div className="nb-score">
                        <span>{(score * 100).toFixed(1)}%</span>
                        <ArrowUpRight size={13} />
                      </div>
                    </button>
                  );
                })}
            </div>
          )}
        </section>
      </div>
    </aside>
  );
};
