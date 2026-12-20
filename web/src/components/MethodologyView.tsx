import React from "react";
import { ArrowLeft, BarChart3, BookOpen, Cpu, Globe2, Headphones, Layers, ShieldCheck } from "lucide-react";
import { AtlasMeta } from "../types";

interface Props {
  meta: AtlasMeta;
  onExploreAtlas: () => void;
}

export const MethodologyView: React.FC<Props> = ({ meta, onExploreAtlas }) => {
  return (
    <div className="method-root">
      <article className="method-sheet">
        <header className="method-hero">
          <h2>How the Atlas of Birdsong Was Made</h2>
          <p className="method-lead">
            An interactive cartographic guide to the vocal landscape of{" "}
            <strong>{meta.speciesCount.toLocaleString()}</strong> bird species across{" "}
            <strong>{meta.orders.length}</strong> avian orders and{" "}
            <strong>{meta.families.length}</strong> families - mapped by how they sound,
            where they live, and how distant lineages converge on remarkably similar voices.
          </p>
          <div className="method-stats" aria-label="Atlas corpus summary">
            <div className="mstat">
              <span className="mstat-val">{meta.speciesCount.toLocaleString()}</span>
              <span className="mstat-lbl">Species mapped</span>
            </div>
            <div className="mstat">
              <span className="mstat-val">{meta.audioDim}-D</span>
              <span className="mstat-lbl">Perch 2.0 audio space</span>
            </div>
            <div className="mstat">
              <span className="mstat-val">{meta.photoDim}-D</span>
              <span className="mstat-lbl">BioCLIP-2 visual space</span>
            </div>
            <div className="mstat">
              <span className="mstat-val">{meta.clusters.length}</span>
              <span className="mstat-lbl">HDBSCAN sound islands</span>
            </div>
          </div>
        </header>

        {/* Figure 1: Handcrafted Editorial Pipeline Diagram */}
        <figure className="method-figure">
          <svg
            viewBox="0 0 760 340"
            className="workflow-svg"
            role="img"
            aria-label="Diagram of the Atlas of Birdsong bioacoustic, visual, and text alignment workflow"
          >
            <defs>
              <marker id="arr-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#3f4750" />
              </marker>
              <marker id="arr-verm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#b83a24" />
              </marker>
              <marker id="arr-prus" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#254e70" />
              </marker>
            </defs>

            {/* Column Headers */}
            <text x="92" y="24" textAnchor="middle" className="wf-col-hdr">SOURCE MEDIA</text>
            <text x="302" y="24" textAnchor="middle" className="wf-col-hdr">FOUNDATION ENCODERS</text>
            <text x="595" y="24" textAnchor="middle" className="wf-col-hdr">ATLAS SURFACES &amp; SEARCH</text>
            <line x1="16" y1="34" x2="744" y2="34" stroke="rgba(20,23,26,0.12)" strokeWidth="1" />

            {/* Track 1: Audio (Primary Acoustic Spine) */}
            <rect x="16" y="58" width="152" height="62" rx="3" fill="#f7f8f9" stroke="rgba(20,23,26,0.22)" />
            <text x="92" y="83" textAnchor="middle" className="wf-title">Xeno-Canto Audio</text>
            <text x="92" y="102" textAnchor="middle" className="wf-meta">5s windows · CC licensed</text>

            <line x1="168" y1="89" x2="212" y2="89" stroke="#3f4750" strokeWidth="1.4" markerEnd="url(#arr-ink)" />

            <rect x="218" y="54" width="168" height="70" rx="3" fill="#ffffff" stroke="#14171a" strokeWidth="1.4" />
            <text x="302" y="80" textAnchor="middle" className="wf-title-bold">Perch 2.0</text>
            <text x="302" y="99" textAnchor="middle" className="wf-mono">1,536-D · species centroid</text>
            <text x="302" y="114" textAnchor="middle" className="wf-sub">All · Songs · Calls layers</text>

            {/* Branch 1A: UMAP + HDBSCAN -> WebGL Atlas */}
            <path d="M 386 74 L 424 74 L 424 68 L 456 68" fill="none" stroke="#254e70" strokeWidth="1.4" markerEnd="url(#arr-prus)" />
            <rect x="462" y="44" width="282" height="48" rx="3" fill="#f7f8f9" stroke="#254e70" strokeWidth="1.2" />
            <text x="603" y="65" textAnchor="middle" className="wf-title">UMAP + HDBSCAN → Deck.gl Map</text>
            <text x="603" y="82" textAnchor="middle" className="wf-meta">8,812 species · 31 sound islands · live FFT sonogram</text>

            {/* Branch 1B: Full 1536-D Cosine -> Convergence Arcs */}
            <path d="M 386 104 L 424 104 L 424 128 L 456 128" fill="none" stroke="#b83a24" strokeWidth="1.5" markerEnd="url(#arr-verm)" />
            <rect x="462" y="104" width="282" height="48" rx="3" fill="rgba(184,58,36,0.06)" stroke="#b83a24" strokeWidth="1.2" />
            <text x="603" y="125" textAnchor="middle" className="wf-title-accent">1,536-D Cosine Lookalikes</text>
            <text x="603" y="142" textAnchor="middle" className="wf-meta">Cross-family &amp; cross-order convergence arcs</text>

            {/* Track 2: Text -> Contrastive Adapter -> Shared 256-D */}
            <rect x="16" y="176" width="152" height="58" rx="3" fill="#f7f8f9" stroke="rgba(20,23,26,0.22)" />
            <text x="92" y="201" textAnchor="middle" className="wf-title">Sound Description</text>
            <text x="92" y="219" textAnchor="middle" className="wf-meta">Plain-English query</text>

            <line x1="168" y1="205" x2="212" y2="205" stroke="#3f4750" strokeWidth="1.4" markerEnd="url(#arr-ink)" />

            <rect x="218" y="172" width="168" height="66" rx="3" fill="#ffffff" stroke="rgba(20,23,26,0.28)" />
            <text x="302" y="196" textAnchor="middle" className="wf-title-bold">BGE-small + MLP</text>
            <text x="302" y="214" textAnchor="middle" className="wf-mono">384-D → 256-D aligned</text>
            <text x="302" y="229" textAnchor="middle" className="wf-sub">Runs locally in browser</text>

            <line x1="386" y1="205" x2="456" y2="205" stroke="#b83a24" strokeWidth="1.4" markerEnd="url(#arr-verm)" />
            {/* Dashed alignment link from Perch 2.0 down to 256-D aligned space */}
            <path d="M 302 124 L 302 156 L 440 156 L 440 192 L 456 192" fill="none" stroke="rgba(20,23,26,0.32)" strokeWidth="1.1" strokeDasharray="3 3" />

            <rect x="462" y="176" width="282" height="58" rx="3" fill="#f7f8f9" stroke="rgba(20,23,26,0.22)" />
            <text x="603" y="200" textAnchor="middle" className="wf-title">In-Browser Neural Sound Search</text>
            <text x="603" y="219" textAnchor="middle" className="wf-meta">Contrastive alignment over Float16 embeddings</text>

            {/* Track 3: Photos -> BioCLIP-2 -> Visual Twins & Range */}
            <rect x="16" y="262" width="152" height="58" rx="3" fill="#f7f8f9" stroke="rgba(20,23,26,0.22)" />
            <text x="92" y="287" textAnchor="middle" className="wf-title">iNaturalist Photos</text>
            <text x="92" y="305" textAnchor="middle" className="wf-meta">CC photos &amp; range tiles</text>

            <line x1="168" y1="291" x2="212" y2="291" stroke="#3f4750" strokeWidth="1.4" markerEnd="url(#arr-ink)" />

            <rect x="218" y="262" width="168" height="58" rx="3" fill="#ffffff" stroke="rgba(20,23,26,0.28)" />
            <text x="302" y="287" textAnchor="middle" className="wf-title-bold">BioCLIP-2</text>
            <text x="302" y="305" textAnchor="middle" className="wf-mono">768-D visual vectors</text>

            <line x1="386" y1="291" x2="456" y2="291" stroke="#254e70" strokeWidth="1.4" markerEnd="url(#arr-prus)" />

            <rect x="462" y="262" width="282" height="58" rx="3" fill="#f7f8f9" stroke="rgba(20,23,26,0.22)" />
            <text x="603" y="287" textAnchor="middle" className="wf-title">Plumage Twins &amp; World Ranges</text>
            <text x="603" y="305" textAnchor="middle" className="wf-meta">Visual similarity · live iNat polygons · eBird taxonomy</text>
          </svg>
          <figcaption className="method-figcaption">
            <strong>Figure 1.</strong> Tri-modal bioacoustic indexing pipeline. Audio embeddings from
            Perch 2.0 anchor both the 2D UMAP soundscape and exact 1,536-D cross-family convergence
            arcs, while BioCLIP-2 and a browser-side contrastive text adapter power visual and
            plain-English search over static Float16 matrices.
          </figcaption>
        </figure>

        <section className="method-section">
          <div className="method-sec-title">
            <Headphones size={16} />
            <h3>1. Listening at Global Scale with Perch 2.0</h3>
          </div>
          <p>
            Every species in the atlas begins with Creative Commons field recordings curated from{" "}
            <strong>Xeno-Canto</strong>. Each recording is sliced into 5-second vocalization windows
            and encoded with Google&apos;s <strong>Perch 2.0</strong> bioacoustic foundation model
            into a <code>{meta.audioDim}-D</code> acoustic embedding.
          </p>
          <p>
            To represent each species fairly without letting outliers dominate, we average its
            recordings into an L2-normalized <strong>species centroid</strong> in{" "}
            <code>{meta.audioDim}-D</code> space (used for UMAP coordinates, cosine neighbors, and
            aligned search) and select the real field recording and exact 5-second window closest to
            that centroid for playback. Separate <strong>Songs</strong> and <strong>Calls</strong>{" "}
            layers repeat this pipeline on song-only and call-only subsets so you can compare
            territorial songs against contact and alarm calls independently.
          </p>
        </section>

        <section className="method-section">
          <div className="method-sec-title">
            <Layers size={16} />
            <h3>2. Cartography &amp; Cross-Family Acoustic Convergence</h3>
          </div>
          <p>
            To draw the global soundscape, the <code>{meta.audioDim}-D</code> embeddings are
            projected into two dimensions with <strong>UMAP</strong> and clustered into regional
            sound islands with <strong>HDBSCAN</strong>. The interactive canvas renders all{" "}
            {meta.speciesCount.toLocaleString()} specimens in WebGL via <strong>Deck.gl</strong>.
          </p>
          <p>
            Crucially, every species&apos; nearest acoustic neighbors - and its{" "}
            <strong>cross-family</strong> and <strong>cross-order lookalikes</strong> - are computed
            by exact cosine similarity in the full <code>{meta.audioDim}-D</code> embedding space,
            never from 2D map distance. Vermilion arcs connect unrelated lineages that evolved
            strikingly similar vocalizations; Prussian blue arcs link close acoustic relatives
            within the same family.
          </p>
        </section>

        <section className="method-section">
          <div className="method-sec-title">
            <Cpu size={16} />
            <h3>3. In-Browser Tri-Modal Search (Zero Backend Inference)</h3>
          </div>
          <p>
            All neural search runs locally in your browser over compact Float16 binary matrices
            served as static files:
          </p>
          <ul className="method-list">
            <li>
              <strong>Plain-English Sound Search:</strong> A lightweight{" "}
              <strong>BGE-small</strong> (<code>{meta.textDim}-D</code>) text encoder runs in-browser
              and passes through a trained contrastive MLP adapter (
              <code>Linear → GELU → LayerNorm → Linear</code>) into a shared{" "}
              <code>256-D</code> audio-aligned space.
            </li>
            <li>
              <strong>Visual Similarity:</strong> Species photographs from{" "}
              <strong>iNaturalist</strong> are embedded with <strong>BioCLIP-2</strong> (
              <code>{meta.photoDim}-D</code>) so you can compare acoustic twins against plumage
              lookalikes.
            </li>
            <li>
              <strong>Live Sonogram:</strong> Audio playback streams through the Web Audio API{" "}
              <code>AnalyserNode</code> to draw a real-time 0–12 kHz scrolling FFT spectrogram
              calibrated to each recording&apos;s Perch 5-second window.
            </li>
          </ul>
        </section>

        <section className="method-section">
          <div className="method-sec-title">
            <Globe2 size={16} />
            <h3>4. Geography, Range Maps &amp; Taxonomy</h3>
          </div>
          <p>
            Geographic coordinates reflect median recording locations plotted over Esri cartographic
            and satellite basemaps, paired with live <strong>iNaturalist</strong> taxon range
            polygons and global sighting tiles. Taxonomic hierarchy (Order › Family › Genus ›
            Species) and regional checklists follow eBird / Clements taxonomy.
          </p>
        </section>

        <section className="method-section">
          <div className="method-sec-title">
            <BarChart3 size={16} />
            <h3>5. Phylogenetic Consistency &amp; Known Caveats</h3>
          </div>
          <p>
            Evaluating exact <code>{meta.audioDim}-D</code> cosine nearest neighbors across all{" "}
            {meta.speciesCount.toLocaleString()} species shows strong phylogenetic structure, with
            songs retaining higher family-level specificity than calls:
          </p>

          <div className="method-table-wrap">
            <table className="method-table">
              <thead>
                <tr>
                  <th>Layer</th>
                  <th>Species</th>
                  <th>Top-1 Same Order</th>
                  <th>Top-1 Same Family</th>
                  <th>Top-10 Same Family</th>
                  <th>Mean Max X-Fam</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><strong>All</strong></td>
                  <td className="num">8,812</td>
                  <td className="num">83.2%</td>
                  <td className="num">60.9%</td>
                  <td className="num">41.1%</td>
                  <td className="num">0.521</td>
                </tr>
                <tr>
                  <td><strong>Songs</strong></td>
                  <td className="num">8,049</td>
                  <td className="num">79.2%</td>
                  <td className="num">51.9%</td>
                  <td className="num">34.6%</td>
                  <td className="num">0.495</td>
                </tr>
                <tr>
                  <td><strong>Calls</strong></td>
                  <td className="num">8,489</td>
                  <td className="num">76.9%</td>
                  <td className="num">46.3%</td>
                  <td className="num">30.7%</td>
                  <td className="num">0.492</td>
                </tr>
              </tbody>
            </table>
          </div>

          <p>
            Orders with highly conserved vocal anatomy cluster tightly (<strong>Passeriformes</strong>{" "}
            <code>94.2%</code>, <strong>Psittaciformes</strong> <code>81.6%</code>,{" "}
            <strong>Apodiformes</strong> <code>78.9%</code>, <strong>Columbiformes</strong>{" "}
            <code>77.4%</code> same-order top-1), whereas orders with simple pure-tone whistles or
            repetitive notes diverge from phylogeny via ecological convergence (
            <strong>Tinamiformes</strong> <code>33.3%</code>, <strong>Gruiformes</strong>{" "}
            <code>39.4%</code>, <strong>Cuculiformes</strong> <code>40.2%</code>). Zero
            cross-family pairs exceed <code>0.80</code> cosine similarity, confirming that trimmed
            centroids filter out gross duplicate or mislabeled recording artifacts.
          </p>

          <ul className="method-list">
            <li>
              <strong>UMAP layout distortion:</strong> UMAP preserves local acoustic neighborhoods,
              not global inter-cluster distances. Always rely on the 1,536-D cosine similarity
              arcs rather than 2D screen distance when comparing distant islands.
            </li>
            <li>
              <strong>Tropical background-chorus bleed:</strong> Co-occurring rainforest species
              can share faint dawn-chorus or insect acoustics within 5-second field windows, slightly
              elevating cross-order similarity among sympatric Neotropical birds.
            </li>
            <li>
              <strong>Sample-size variance:</strong> Rare species with only 1–2 Xeno-Canto
              recordings have noisier centroids than well-sampled species averaged over dozens of
              clips.
            </li>
          </ul>
        </section>

        <section className="method-section method-transparency">
          <div className="method-sec-title">
            <ShieldCheck size={16} />
            <h3>6. Media Provenance &amp; AI Transparency</h3>
          </div>
          <p>
            <strong>All bird photographs and audio recordings in this atlas are authentic</strong>{" "}
            Creative Commons observations contributed by naturalists and recordists on{" "}
            <strong>iNaturalist</strong> and <strong>Xeno-Canto</strong>, with individual recordist
            credits and license badges shown in every specimen drawer. Species without an available
            Creative Commons photograph display a plain typographic placeholder - never a synthetic
            bird image.
          </p>
          <p>
            The only AI-generated visual asset in the application is the decorative watercolor
            songbird vignette displayed on the initial loading screen, which is explicitly labeled
            as AI-generated artwork.
          </p>
        </section>

        <footer className="method-footer">
          <button type="button" className="method-back-btn" onClick={onExploreAtlas}>
            <ArrowLeft size={15} />
            <span>Return to Acoustic Map</span>
          </button>
          <span className="method-colophon">
            <BookOpen size={14} /> Atlas of Birdsong · Perch 2.0 · BioCLIP-2 · Deck.gl
          </span>
        </footer>
      </article>
    </div>
  );
};
