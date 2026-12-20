import React, { useMemo, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  Compass,
  GitBranch,
  Globe2,
  Search,
  Sparkles,
  Volume2,
  X,
} from "lucide-react";
import { SpeciesRecord } from "../types";
import { getOrderColor, rgbToCss } from "../colors";

interface Props {
  species: SpeciesRecord[];
  selectedIdx: number | null;
  onSelectSpecies: (idx: number, autoPlay?: boolean) => void;
  onJumpToOrderOnMap: (order: string, tab: "acoustic" | "world") => void;
  onJumpToFamilyOnMap: (order: string, family: string, tab: "acoustic" | "world") => void;
}

interface FamilyNode {
  fam: string;
  famSci: string;
  species: SpeciesRecord[];
  avgXfam: number;
}

interface OrderNode {
  order: string;
  count: number;
  avgXfam: number;
  families: FamilyNode[];
}

export const PhylogenyView: React.FC<Props> = ({
  species,
  selectedIdx,
  onSelectSpecies,
  onJumpToOrderOnMap,
  onJumpToFamilyOnMap,
}) => {
  const tree = useMemo<OrderNode[]>(() => {
    const orderMap = new Map<
      string,
      {
        order: string;
        count: number;
        avgXfam: number;
        families: Map<string, FamilyNode>;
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

    return Array.from(orderMap.values())
      .map((o) => {
        const fams = Array.from(o.families.values())
          .map((f) => ({
            ...f,
            avgXfam: f.avgXfam / Math.max(1, f.species.length),
            species: [...f.species].sort((a, b) => a.name.localeCompare(b.name)),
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
  }, [species]);

  const totalFamilies = useMemo(
    () => tree.reduce((acc, o) => acc + o.families.length, 0),
    [tree]
  );

  const [filter, setFilter] = useState<string>("");
  const [expandedOrders, setExpandedOrders] = useState<Set<string>>(
    () => new Set(tree[0] ? [tree[0].order] : [])
  );
  const [expandedFamilies, setExpandedFamilies] = useState<Set<string>>(
    () => new Set(tree[0]?.families[0] ? [`${tree[0].order}::${tree[0].families[0].fam}`] : [])
  );
  const [showAllFamilySpecies, setShowAllFamilySpecies] = useState<Set<string>>(() => new Set());

  const q = filter.trim().toLowerCase();

  const filteredTree = useMemo(() => {
    if (!q) return tree;
    const out: OrderNode[] = [];
    for (const o of tree) {
      const orderMatches = o.order.toLowerCase().includes(q);
      if (orderMatches) {
        out.push(o);
        continue;
      }
      const matchedFams: FamilyNode[] = [];
      for (const f of o.families) {
        const famMatches =
          f.fam.toLowerCase().includes(q) || f.famSci.toLowerCase().includes(q);
        if (famMatches) {
          matchedFams.push(f);
        } else {
          const matchedSp = f.species.filter(
            (s) => s.name.toLowerCase().includes(q) || s.sci.toLowerCase().includes(q)
          );
          if (matchedSp.length > 0) {
            matchedFams.push({ ...f, species: matchedSp });
          }
        }
      }
      if (matchedFams.length > 0) {
        out.push({
          ...o,
          families: matchedFams,
          count: matchedFams.reduce((acc, f) => acc + f.species.length, 0),
        });
      }
    }
    return out;
  }, [tree, q]);

  const toggleOrder = (order: string) => {
    setExpandedOrders((prev) => {
      const next = new Set(prev);
      if (next.has(order)) next.delete(order);
      else next.add(order);
      return next;
    });
  };

  const toggleFamily = (key: string) => {
    setExpandedFamilies((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  };

  const collapseAll = () => {
    setExpandedOrders(new Set());
    setExpandedFamilies(new Set());
  };

  const expandTopOrders = () => {
    setExpandedOrders(new Set(tree.slice(0, 5).map((o) => o.order)));
  };

  return (
    <div className="ptree-root">
      <div className="ptree-sheet">
        <header className="ptree-header">
          <div>
            <h2>Avian Phylogenetic Tree</h2>
            <p className="ptree-sub">
              {tree.length} orders · {totalFamilies} families · {species.length.toLocaleString()} species.
              Expand any branch to inspect families and listen to species recordings.
            </p>
          </div>
          <div className="ptree-controls">
            <div className="ptree-search">
              <Search size={14} />
              <input
                type="text"
                value={filter}
                onChange={(e) => setFilter(e.target.value)}
                placeholder="Filter order, family, or species..."
                aria-label="Filter phylogenetic tree"
              />
              {filter && (
                <button
                  type="button"
                  className="ptree-clear-btn"
                  onClick={() => setFilter("")}
                  aria-label="Clear filter"
                >
                  <X size={13} />
                </button>
              )}
            </div>
            <button type="button" className="ptree-ctrl-btn" onClick={expandTopOrders}>
              Expand Top 5
            </button>
            <button type="button" className="ptree-ctrl-btn" onClick={collapseAll}>
              Collapse All
            </button>
          </div>
        </header>

        <div className="ptree-trunk">
          <div className="ptree-root-node">
            <GitBranch size={15} className="brand-icon" />
            <span className="ptree-root-label">Aves</span>
            <span className="ptree-count-pill">{species.length.toLocaleString()} species</span>
          </div>

          {filteredTree.length === 0 ? (
            <div className="ptree-empty">No orders, families, or species match &ldquo;{filter}&rdquo;.</div>
          ) : (
            <ul className="ptree-branch-list ptree-orders">
              {filteredTree.map((o) => {
                const rgb = getOrderColor(o.order);
                const isOrderOpen = Boolean(q) || expandedOrders.has(o.order);
                return (
                  <li key={o.order} className="ptree-node ptree-order-node">
                    <div className="ptree-row ptree-order-row">
                      <button
                        type="button"
                        className="ptree-toggle"
                        onClick={() => toggleOrder(o.order)}
                        aria-expanded={isOrderOpen}
                      >
                        {isOrderOpen ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
                        <span className="ptree-dot" style={{ background: rgbToCss(rgb) }} />
                        <span className="ptree-order-name">{o.order}</span>
                        <span className="ptree-meta">
                          {o.families.length} {o.families.length === 1 ? "family" : "families"} ·{" "}
                          {o.count.toLocaleString()} spp.
                        </span>
                      </button>
                      <div className="ptree-row-actions">
                        <button
                          type="button"
                          className="ptree-action-btn"
                          onClick={() => onJumpToOrderOnMap(o.order, "acoustic")}
                          title="Highlight order on Acoustic Map"
                        >
                          <Compass size={12} /> Acoustic
                        </button>
                        <button
                          type="button"
                          className="ptree-action-btn"
                          onClick={() => onJumpToOrderOnMap(o.order, "world")}
                          title="Show order on World Map"
                        >
                          <Globe2 size={12} /> World
                        </button>
                      </div>
                    </div>

                    {isOrderOpen && (
                      <ul className="ptree-branch-list ptree-families">
                        {o.families.map((f) => {
                          const famKey = `${o.order}::${f.fam}`;
                          const isFamOpen =
                            (Boolean(q) && f.species.length <= 25) || expandedFamilies.has(famKey);
                          const showAll = showAllFamilySpecies.has(famKey);
                          const visibleSpecies = showAll ? f.species : f.species.slice(0, 30);

                          return (
                            <li key={famKey} className="ptree-node ptree-family-node">
                              <div className="ptree-row ptree-family-row">
                                <button
                                  type="button"
                                  className="ptree-toggle"
                                  onClick={() => toggleFamily(famKey)}
                                  aria-expanded={isFamOpen}
                                >
                                  {isFamOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                                  <span className="ptree-family-name">{f.fam}</span>
                                  <span className="ptree-family-sci">{f.famSci}</span>
                                  <span className="ptree-meta">{f.species.length} spp.</span>
                                </button>
                                <div className="ptree-row-actions">
                                  <button
                                    type="button"
                                    className="ptree-action-btn"
                                    onClick={() => onJumpToFamilyOnMap(o.order, f.fam, "acoustic")}
                                  >
                                    <Compass size={12} /> Acoustic
                                  </button>
                                  <button
                                    type="button"
                                    className="ptree-action-btn"
                                    onClick={() => onJumpToFamilyOnMap(o.order, f.fam, "world")}
                                  >
                                    <Globe2 size={12} /> World
                                  </button>
                                </div>
                              </div>

                              {isFamOpen && (
                                <ul className="ptree-branch-list ptree-species-list">
                                  {visibleSpecies.map((sp) => {
                                    const isSel = selectedIdx === sp.i;
                                    const topXfam = sp.xfam[0];
                                    const twin = topXfam ? species[topXfam[0]] : null;
                                    return (
                                      <li key={sp.i} className="ptree-node ptree-species-node">
                                        <button
                                          type="button"
                                          className={`ptree-species-row ${isSel ? "selected" : ""}`}
                                          onClick={() => onSelectSpecies(sp.i, true)}
                                        >
                                          {sp.img ? (
                                            <img
                                              src={sp.img}
                                              alt=""
                                              className="ptree-sp-thumb"
                                              loading="lazy"
                                            />
                                          ) : (
                                            <span className="ptree-sp-thumb ptree-sp-thumb-empty">
                                              <Volume2 size={13} />
                                            </span>
                                          )}
                                          <span className="ptree-sp-names">
                                            <span className="ptree-sp-common">{sp.name}</span>
                                            <span className="ptree-sp-sci">{sp.sci}</span>
                                          </span>
                                          {twin && topXfam && (
                                            <span className="ptree-sp-twin" title={`Closest cross-family lookalike: ${twin.name}`}>
                                              <Sparkles size={11} />
                                              {twin.name} ({(topXfam[1] * 100).toFixed(0)}%)
                                            </span>
                                          )}
                                          <span className="ptree-listen-pill">
                                            <Volume2 size={12} /> Listen
                                          </span>
                                        </button>
                                      </li>
                                    );
                                  })}
                                  {!showAll && f.species.length > 30 && (
                                    <li className="ptree-node">
                                      <button
                                        type="button"
                                        className="ptree-more-btn"
                                        onClick={() =>
                                          setShowAllFamilySpecies((prev) => {
                                            const next = new Set(prev);
                                            next.add(famKey);
                                            return next;
                                          })
                                        }
                                      >
                                        Show all {f.species.length} species in {f.fam}
                                      </button>
                                    </li>
                                  )}
                                </ul>
                              )}
                            </li>
                          );
                        })}
                      </ul>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </div>
    </div>
  );
};
