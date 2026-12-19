export interface ClusterMeta {
  id: number;
  label: string;
  x: number;
  y: number;
  count: number;
  r?: number;
}

export interface AtlasMeta {
  speciesCount: number;
  audioDim: number;
  photoDim: number;
  textDim: number;
  orders: string[];
  families: string[];
  regions: string[];
  clusters: ClusterMeta[];
}

export interface SpeciesRecord {
  i: number;
  code: string;
  name: string;
  sci: string;
  fam: string;
  famSci: string;
  ord: string;
  x: number;
  y: number;
  c: number;
  img: string;
  imgAttr: string;
  imgLic: string;
  aud: string;
  audStart: number;
  audAttr: string;
  audLic: string;
  audDur: number | null;
  reg: string[];
  voc: string;
  /** [neighborIndex, cosineSim, isCrossFamily (0|1)] */
  nn: [number, number, number][];
  /** [neighborIndex, cosineSim] */
  xfam: [number, number][];
  xfamMax: number;
  hasPhoto: boolean;
  /** Enriched geographic & iNaturalist fields */
  inat?: number | null;
  lat?: number | null;
  lon?: number | null;
  cnt?: string;
  geoExact?: boolean;
}

export interface AtlasPayload {
  meta: AtlasMeta;
  species: SpeciesRecord[];
}

export type AtlasTab = "acoustic" | "world" | "phylogeny" | "report" | "about";
export type VocalLayer = "all" | "song" | "call";
export type SearchMode = "species" | "sound" | "photo" | "audio";

export interface VocalLayerEntry {
  x: number;
  y: number;
  c: number;
  aud: string;
  audStart: number;
  audAttr: string;
  audLic: string;
  nn: [number, number, number][];
  xfam: [number, number][];
  xfamMax: number;
}

export interface VocalLayerOverlay {
  vocalType: "song" | "call";
  speciesCount: number;
  clusters: ClusterMeta[];
  entries: Record<string, VocalLayerEntry>;
}

export interface SearchHit {
  index: number;
  score: number;
  reason?: string;
}
