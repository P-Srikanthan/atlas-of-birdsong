import React, { useEffect, useMemo, useState } from "react";
import { ArrowLeft, BookOpen, ExternalLink, FileText, Search, X } from "lucide-react";

interface Props {
  onExploreAtlas: () => void;
}

interface RefEntry {
  id: string;
  firstAuthor: string;
  year: string;
  text: string;
  url: string | null;
}

type Block =
  | { type: "p"; text: string }
  | { type: "ul"; items: string[] }
  | { type: "ol"; items: string[] }
  | { type: "fig"; caption: string; src: string }
  | { type: "table"; headers: string[]; rows: string[][] };

interface ReportSection {
  id: string;
  num: string;
  title: string;
  blocks: Block[];
}

function normalizeStr(s: string): string {
  return s
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase();
}

function parseReferences(lines: string[]): RefEntry[] {
  const refs: RefEntry[] = [];
  for (const raw of lines) {
    const line = raw.trim();
    if (!line.startsWith("- ")) continue;
    const body = line.slice(2).trim();
    const urlMatch = body.match(/https?:\/\/\S+$/);
    const url = urlMatch ? urlMatch[0].replace(/[.,;)]+$/, "") : null;
    const text = url ? body.replace(urlMatch![0], "").trim() : body;
    const yearMatch = text.match(/\((\d{4})\)/);
    const year = yearMatch ? yearMatch[1] : "";
    const firstAuthor = text.split(",")[0].trim();
    refs.push({
      id: `${normalizeStr(firstAuthor).replace(/[^a-z0-9]+/g, "-")}-${year}`,
      firstAuthor,
      year,
      text,
      url,
    });
  }
  return refs;
}

function parseMarkdown(md: string): { sections: ReportSection[]; references: RefEntry[] } {
  const lines = md.replace(/\r\n/g, "\n").split("\n");
  const sections: ReportSection[] = [];
  let references: RefEntry[] = [];
  let current: ReportSection | null = null;
  let inRefs = false;
  const refLines: string[] = [];

  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (line.startsWith("# ")) {
      i++;
      continue;
    }
    if (line.startsWith("## ")) {
      const heading = line.slice(3).trim();
      const numMatch = heading.match(/^(\d+)\.\s*(.*)$/);
      const num = numMatch ? numMatch[1] : "";
      const title = numMatch ? numMatch[2] : heading;
      if (title.toLowerCase() === "references") {
        inRefs = true;
        current = null;
        i++;
        continue;
      }
      inRefs = false;
      current = {
        id: `report-sec-${num || sections.length + 1}`,
        num,
        title,
        blocks: [],
      };
      sections.push(current);
      i++;
      continue;
    }

    if (inRefs) {
      refLines.push(line);
      i++;
      continue;
    }

    if (!current || !line.trim()) {
      i++;
      continue;
    }

    // Figure
    const figMatch = line.trim().match(/^!\[(.*?)\]\((.*?)\)$/);
    if (figMatch) {
      const caption = figMatch[1];
      const rawPath = figMatch[2];
      const fileName = rawPath.split("/").pop() || rawPath;
      current.blocks.push({ type: "fig", caption, src: `/figures/${fileName}` });
      i++;
      continue;
    }

    // Table
    if (line.trim().startsWith("|") && i + 1 < lines.length && lines[i + 1].trim().startsWith("|---")) {
      const parseRow = (r: string) =>
        r
          .trim()
          .replace(/^\|/, "")
          .replace(/\|$/, "")
          .split("|")
          .map((c) => c.trim());
      const headers = parseRow(line);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        rows.push(parseRow(lines[i]));
        i++;
      }
      current.blocks.push({ type: "table", headers, rows });
      continue;
    }

    // Unordered list
    if (/^\s*-\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*-\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*-\s+/, "").trim());
        i++;
      }
      current.blocks.push({ type: "ul", items });
      continue;
    }

    // Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*\d+\.\s+/, "").trim());
        i++;
      }
      current.blocks.push({ type: "ol", items });
      continue;
    }

    // Paragraph
    const paraLines: string[] = [line.trim()];
    i++;
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !lines[i].startsWith("## ") &&
      !lines[i].trim().startsWith("![") &&
      !lines[i].trim().startsWith("|") &&
      !/^\s*-\s+/.test(lines[i]) &&
      !/^\s*\d+\.\s+/.test(lines[i])
    ) {
      paraLines.push(lines[i].trim());
      i++;
    }
    current.blocks.push({ type: "p", text: paraLines.join(" ") });
  }

  references = parseReferences(refLines);
  return { sections, references };
}

/** Strip inline DOI / CRAN URLs from prose & citation cells so citations read cleanly */
function stripInlineDois(text: string): string {
  return text.replace(/[,;]\s*https?:\/\/(?:doi\.org|CRAN\.R-project\.org)\/[^\s;)\],]+/g, "");
}

function matchReference(label: string, refs: RefEntry[]): RefEntry | null {
  const norm = normalizeStr(label);
  const yearMatch = norm.match(/\b(19|20)\d{2}\b/);
  if (!yearMatch) return null;
  const year = yearMatch[0];
  for (const r of refs) {
    if (r.year !== year) continue;
    const authorNorm = normalizeStr(r.firstAuthor);
    if (norm.includes(authorNorm)) return r;
  }
  return null;
}

export const DeepDiveReportView: React.FC<Props> = ({ onExploreAtlas }) => {
  const [rawMd, setRawMd] = useState<string>("");
  const [loadErr, setLoadErr] = useState<string | null>(null);
  const [selectedRefId, setSelectedRefId] = useState<string | null>(null);
  const [refPanelOpen, setRefPanelOpen] = useState<boolean>(false);
  const [refFilter, setRefFilter] = useState<string>("");

  useEffect(() => {
    fetch("/report/deep_dive_report.md")
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.text();
      })
      .then(setRawMd)
      .catch((e) => setLoadErr(`Could not load report: ${e.message}`));
  }, []);

  const { sections, references } = useMemo(() => parseMarkdown(rawMd), [rawMd]);

  const openCitation = (ref: RefEntry) => {
    setSelectedRefId(ref.id);
    setRefPanelOpen(true);
    setRefFilter("");
  };

  const renderInline = (rawText: string, keyPrefix: string): React.ReactNode[] => {
    const cleaned = stripInlineDois(rawText);
    // Tokenize inline code, italics, bold, URLs, and Author (Year) / Author, Year citations
    const tokenRegex =
      /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|https?:\/\/[^\s)]+|(?:(?:van|de|di|von|la)\s+)?[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'-]+(?:\s+(?:et al\.|&\s+[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'-]+))?(?:,\s*\d{4}|\s+\(\d{4}\)))/g;
    const out: React.ReactNode[] = [];
    let last = 0;
    let m: RegExpExecArray | null;
    let idx = 0;

    while ((m = tokenRegex.exec(cleaned)) !== null) {
      if (m.index > last) {
        out.push(cleaned.slice(last, m.index));
      }
      const tok = m[0];
      const k = `${keyPrefix}-${idx++}`;

      if (tok.startsWith("`") && tok.endsWith("`")) {
        out.push(
          <code key={k} className="report-code">
            {tok.slice(1, -1)}
          </code>
        );
      } else if (tok.startsWith("**") && tok.endsWith("**")) {
        out.push(<strong key={k}>{tok.slice(2, -2)}</strong>);
      } else if (tok.startsWith("*") && tok.endsWith("*")) {
        out.push(<em key={k}>{tok.slice(1, -1)}</em>);
      } else if (tok.startsWith("http://") || tok.startsWith("https://")) {
        out.push(
          <a key={k} href={tok} target="_blank" rel="noopener noreferrer" className="report-ext-link">
            {tok.replace(/^https?:\/\//, "")}
          </a>
        );
      } else {
        const ref = matchReference(tok, references);
        if (ref) {
          out.push(
            <button
              key={k}
              type="button"
              className={`cite-pill ${selectedRefId === ref.id && refPanelOpen ? "active" : ""}`}
              onClick={() => openCitation(ref)}
              title={`View citation: ${ref.firstAuthor} (${ref.year})`}
            >
              {tok}
            </button>
          );
        } else {
          out.push(tok);
        }
      }
      last = m.index + tok.length;
    }
    if (last < cleaned.length) {
      out.push(cleaned.slice(last));
    }
    return out;
  };

  const filteredRefs = useMemo(() => {
    const q = refFilter.trim().toLowerCase();
    const list = q ? references.filter((r) => r.text.toLowerCase().includes(q)) : references;
    if (!selectedRefId) return list;
    const active = list.find((r) => r.id === selectedRefId);
    if (!active) return list;
    return [active, ...list.filter((r) => r.id !== selectedRefId)];
  }, [references, refFilter, selectedRefId]);

  if (loadErr) {
    return (
      <div className="report-root">
        <div className="report-sheet">
          <p className="err-msg">{loadErr}</p>
        </div>
      </div>
    );
  }

  return (
    <div className={`report-root ${refPanelOpen ? "refs-open" : ""}`}>
      <div className="report-layout">
        {/* Left TOC */}
        <aside className="report-toc" aria-label="Report sections">
          <div className="report-toc-title">
            <FileText size={13} /> Contents
          </div>
          <nav className="report-toc-list">
            {sections.map((sec) => (
              <a key={sec.id} href={`#${sec.id}`} className="report-toc-link">
                <span className="report-toc-num">{sec.num}.</span> {sec.title}
              </a>
            ))}
          </nav>
          <button
            type="button"
            className="report-open-refs-btn"
            onClick={() => setRefPanelOpen((v) => !v)}
          >
            <BookOpen size={13} />
            {refPanelOpen ? "Hide" : "Show"} References ({references.length})
          </button>
        </aside>

        {/* Main Editorial Report */}
        <article className="report-sheet">
          <header className="report-hero">
            <h2>Atlas of Birdsong</h2>
            <p className="report-lead">
              A strictly separated Songs-only (n = 7,449) and Calls-only (n = 7,835) evolutionary
              and methodological audit across 8,812 bird species in Perch 2.0&apos;s 1,536-D acoustic
              space. Click any inline citation to inspect references in the side panel without
              losing your place.
            </p>
            <div className="report-hero-actions">
              <button type="button" className="method-cta" onClick={onExploreAtlas}>
                <ArrowLeft size={14} /> Explore Interactive Atlas
              </button>
              <button
                type="button"
                className="report-refs-toggle"
                onClick={() => setRefPanelOpen((v) => !v)}
              >
                <BookOpen size={14} /> References ({references.length})
              </button>
            </div>
            {sections.length > 0 && (
              <div className="report-mobile-toc">
                <select
                  aria-label="Jump to report section"
                  defaultValue=""
                  onChange={(e) => {
                    const targetId = e.target.value;
                    if (!targetId) return;
                    const el = document.getElementById(targetId);
                    if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
                    e.currentTarget.value = "";
                  }}
                >
                  <option value="">Jump to section...</option>
                  {sections.map((sec) => (
                    <option key={sec.id} value={sec.id}>
                      {sec.num}. {sec.title}
                    </option>
                  ))}
                </select>
              </div>
            )}
          </header>

          {sections.map((sec) => (
            <section key={sec.id} id={sec.id} className="report-section">
              <h3>
                <span className="report-sec-num">{sec.num}.</span> {sec.title}
              </h3>
              {sec.blocks.map((b, bi) => {
                const bk = `${sec.id}-b-${bi}`;
                if (b.type === "p") {
                  return <p key={bk}>{renderInline(b.text, bk)}</p>;
                }
                if (b.type === "ul") {
                  return (
                    <ul key={bk} className="report-list">
                      {b.items.map((it, ii) => (
                        <li key={`${bk}-${ii}`}>{renderInline(it, `${bk}-${ii}`)}</li>
                      ))}
                    </ul>
                  );
                }
                if (b.type === "ol") {
                  return (
                    <ol key={bk} className="report-list">
                      {b.items.map((it, ii) => (
                        <li key={`${bk}-${ii}`}>{renderInline(it, `${bk}-${ii}`)}</li>
                      ))}
                    </ol>
                  );
                }
                if (b.type === "fig") {
                  return (
                    <figure key={bk} className="report-figure">
                      <img src={b.src} alt={b.caption} loading="lazy" />
                      <figcaption>{b.caption}</figcaption>
                    </figure>
                  );
                }
                if (b.type === "table") {
                  return (
                    <div key={bk} className="report-table-wrap">
                      <table className="report-table">
                        <thead>
                          <tr>
                            {b.headers.map((h, hi) => (
                              <th key={hi}>{renderInline(h, `${bk}-h-${hi}`)}</th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {b.rows.map((row, ri) => (
                            <tr key={ri}>
                              {row.map((cell, ci) => (
                                <td key={ci}>{renderInline(cell, `${bk}-r-${ri}-c-${ci}`)}</td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  );
                }
                return null;
              })}
            </section>
          ))}
        </article>

        {/* Right Sticky Reference Side Panel */}
        {refPanelOpen && (
          <aside className="report-ref-panel" aria-label="References panel">
            <div className="report-ref-panel-hdr">
              <div className="report-ref-panel-title">
                <BookOpen size={14} /> References ({references.length})
              </div>
              <button
                type="button"
                className="icon-btn"
                aria-label="Close references"
                onClick={() => setRefPanelOpen(false)}
              >
                <X size={15} />
              </button>
            </div>
            <div className="report-ref-search">
              <Search size={13} />
              <input
                type="text"
                placeholder="Filter references..."
                value={refFilter}
                onChange={(e) => setRefFilter(e.target.value)}
              />
            </div>
            <div className="report-ref-list">
              {filteredRefs.map((ref) => {
                const isSelected = ref.id === selectedRefId;
                return (
                  <div
                    key={ref.id}
                    className={`report-ref-card ${isSelected ? "selected" : ""}`}
                    onClick={() => setSelectedRefId(ref.id)}
                  >
                    {isSelected && <div className="report-ref-badge">Selected citation</div>}
                    <div className="report-ref-text">{renderInline(ref.text, `ref-${ref.id}`)}</div>
                    {ref.url && (
                      <a
                        href={ref.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="report-ref-doi"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <ExternalLink size={11} /> {ref.url.replace(/^https?:\/\//, "")}
                      </a>
                    )}
                  </div>
                );
              })}
            </div>
          </aside>
        )}
      </div>
    </div>
  );
};
