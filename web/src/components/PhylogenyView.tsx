import React, { useMemo, useState } from "react";
import { GitBranch, Sparkles, Compass, Globe2, Volume2 } from "lucide-react";
import { SpeciesRecord } from "../types";
import { getOrderColor, rgbToCss } from "../colors";

interface Props {
  species: SpeciesRecord[];
  selectedIdx: number | null;
  onSelectSpecies: (idx: number, autoPlay?: boolean) => void;
  onJumpToOrderOnMap: (order: string, tab: "acoustic" | "world") => void;
  onJumpToFamilyOnMap: (order: string, family: string, tab: "acoustic" | "world") => void;
}

export const PhylogenyView: React.FC<Props> = ({
  species,
  selectedIdx,
  onSelectSpecies,
  onJumpToOrderOnMap,
  onJumpToFamilyOnMap,
}) => {
  // Build Order -> Family -> Species tree with acoustic convergence metrics
  const tree = useMemo(() => {
    const orderMap = new Map<
      string,
      {
        order: string;
        count: number;
        avgXfam: number;
        families: Map<
          string,
          {
            fam: string;
            famSci: string;
            species: SpeciesRecord[];
            avgXfam: number;
          }
        >;
      }
    >();

    for (const sp of species) {
      let o = orderMap.get(sp.ord);
      if (!o) {
        o = { order: sp.ord, count: 0, avgXfam: 0, families: new Map() };
        orderMap.set(sp.ord, o);
      }
      o.count++;
      o.avgXfam += sp.xfamMax;

      let f = o.families.get(sp.fam);
      if (!f) {
        f = { fam: sp.fam, famSci: sp.famSci, species: [], avgXfam: 0 };
        o.families.set(sp.fam, f);
      }
      f.species.push(sp);
      f.avgXfam += sp.xfamMax;
    }

    const orders = Array.from(orderMap.values())
      .map((o) => {
        const fams = Array.from(o.families.values())
          .map((f) => ({
            ...f,
            avgXfam: f.avgXfam / Math.max(1, f.species.length),
            species: [...f.species].sort((a, b) => b.xfamMax - a.xfamMax),
          }))
          .sort((a, b) => b.species.length - a.species.length);
        return {
          order: o.order,
          count: o.count,
          avgXfam: o.avgXfam / Math.max(1, o.count),
          families: fams,
        };
      })
      .sort((a, b) => b.count - a.count);

    return orders;
  }, [species]);

  const [activeOrder, setActiveOrder] = useState<string>(tree[0]?.order || "Passeriformes");
  const currentOrderObj = useMemo(
    () => tree.find((o) => o.order === activeOrder) || tree[0],
    [tree, activeOrder]
  );

  const [activeFamily, setActiveFamily] = useState<string>(
    currentOrderObj?.families[0]?.fam || ""
  );
  const currentFamilyObj = useMemo(
    () =>
      currentOrderObj?.families.find((f) => f.fam === activeFamily) ||
      currentOrderObj?.families[0],
    [currentOrderObj, activeFamily]
  );

  return (
    <div className="phylo-root">
      <div className="phylo-columns">
        {/* Column 1: Avian Orders */}
        <section className="phylo-col">
          <div className="phylo-col-header">
            <GitBranch size={14} className="brand-icon" />
            <span>Avian Orders ({tree.length})</span>
          </div>
          <div className="phylo-list">
            {tree.map((o) => {
              const rgb = getOrderColor(o.order);
              const isAct = currentOrderObj?.order === o.order;
              return (
                <button
                  key={o.order}
                  type="button"
                  className={`phylo-row ${isAct ? "active" : ""}`}
                  onClick={() => {
                    setActiveOrder(o.order);
                    setActiveFamily(o.families[0]?.fam || "");
                  }}
                >
                  <span className="phylo-bar" style={{ background: rgbToCss(rgb) }} />
                  <div className="phylo-row-main">
                    <span className="phylo-name">{o.order}</span>
                    <span className="phylo-sub">
                      {o.families.length} {o.families.length === 1 ? "family" : "families"}
                    </span>
                  </div>
                  <span className="phylo-count">{o.count.toLocaleString()}</span>
                </button>
              );
            })}
          </div>
        </section>

        {/* Column 2: Families in Selected Order */}
        <section className="phylo-col">
          <div className="phylo-col-header">
            <span>
              {currentOrderObj?.order} Families ({currentOrderObj?.families.length || 0})
            </span>
            {currentOrderObj && (
              <div className="phylo-jump-btns">
                <button
                  type="button"
                  className="phylo-mini-btn"
                  onClick={() => onJumpToOrderOnMap(currentOrderObj.order, "acoustic")}
                  title="Highlight this Order on Acoustic Map"
                >
                  <Compass size={12} /> Acoustic
                </button>
                <button
                  type="button"
                  className="phylo-mini-btn"
                  onClick={() => onJumpToOrderOnMap(currentOrderObj.order, "world")}
                  title="Show this Order on World Map"
                >
                  <Globe2 size={12} /> World
                </button>
              </div>
            )}
          </div>
          <div className="phylo-list">
            {currentOrderObj?.families.map((f) => {
              const isAct = currentFamilyObj?.fam === f.fam;
              return (
                <button
                  key={f.fam}
                  type="button"
                  className={`phylo-row ${isAct ? "active" : ""}`}
                  onClick={() => setActiveFamily(f.fam)}
                >
                  <div className="phylo-row-main">
                    <span className="phylo-name">{f.fam}</span>
                    <span className="phylo-sub">
                      <em>{f.famSci}</em> · avg X-fam {(f.avgXfam * 100).toFixed(0)}%
                    </span>
                  </div>
                  <span className="phylo-count">{f.species.length}</span>
                </button>
              );
            })}
          </div>
        </section>

        {/* Column 3: Species in Selected Family (sorted by acoustic convergence!) */}
        <section className="phylo-col phylo-col-wide">
          <div className="phylo-col-header">
            <span>
              {currentFamilyObj?.fam} ({currentFamilyObj?.species.length || 0} species)
            </span>
            {currentOrderObj && currentFamilyObj && (
              <div className="phylo-jump-btns">
                <button
                  type="button"
                  className="phylo-mini-btn"
                  onClick={() =>
                    onJumpToFamilyOnMap(currentOrderObj.order, currentFamilyObj.fam, "acoustic")
                  }
                >
                  <Compass size={12} /> View on Acoustic Map
                </button>
                <button
                  type="button"
                  className="phylo-mini-btn"
                  onClick={() =>
                    onJumpToFamilyOnMap(currentOrderObj.order, currentFamilyObj.fam, "world")
                  }
                >
                  <Globe2 size={12} /> View on World Map
                </button>
              </div>
            )}
          </div>
          <div className="phylo-species-grid">
            {currentFamilyObj?.species.map((sp) => {
              const topXf = sp.xfam[0] ? species[sp.xfam[0][0]] : null;
              const isSel = selectedIdx === sp.i;
              return (
                <button
                  key={sp.i}
                  type="button"
                  className={`phylo-sp-card ${isSel ? "selected" : ""}`}
                  onClick={() => onSelectSpecies(sp.i, true)}
                >
                  {sp.img ? (
                    <img src={sp.img} alt={sp.name} className="phylo-sp-img" loading="lazy" />
                  ) : (
                    <div className="phylo-sp-img phylo-sp-empty">
                      <Volume2 size={16} />
                    </div>
                  )}
                  <div className="phylo-sp-body">
                    <div className="phylo-sp-name">{sp.name}</div>
                    <div className="phylo-sp-sci">
                      {sp.sci} {sp.cnt ? `· ${sp.cnt}` : ""}
                    </div>
                    {topXf && (
                      <div className="phylo-sp-twin">
                        <Sparkles size={10} />
                        <span>
                          Sounds like {topXf.name} ({topXf.fam}, {(sp.xfam[0][1] * 100).toFixed(0)}%)
                        </span>
                      </div>
                    )}
                  </div>
                </button>
              );
            })}
          </div>
        </section>
      </div>
    </div>
  );
};
