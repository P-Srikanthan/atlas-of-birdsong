/**
 * Fast client-side Float16 binary embedding loader, cosine similarity search,
 * and lightweight contrastive adapter forward pass for plain-English sound search.
 */

export interface TensorBlob {
  shape: number[];
  b64: string;
}

export interface HeadWeights {
  w1: TensorBlob;
  b1: TensorBlob;
  ln_w: TensorBlob;
  ln_b: TensorBlob;
  w2: TensorBlob;
  b2: TensorBlob;
}

export interface WebAdapterWeights {
  sharedDim: number;
  textDim: number;
  photoDim: number;
  audioDim: number;
  textProj: HeadWeights;
  photoProj: HeadWeights;
}

interface DecodedHead {
  w1: Float32Array;
  b1: Float32Array;
  lnW: Float32Array;
  lnB: Float32Array;
  w2: Float32Array;
  b2: Float32Array;
  inDim: number;
  hiddenDim: number;
  outDim: number;
}

/** IEEE 754 half-precision (uint16) to float32 decoder */
export function decodeFloat16Buffer(buf: ArrayBuffer): Float32Array {
  const u16 = new Uint16Array(buf);
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i];
    const sign = (h & 0x8000) ? -1 : 1;
    const exp = (h >> 10) & 0x1f;
    const frac = h & 0x03ff;
    if (exp === 0) {
      out[i] = sign * 5.960464477539063e-8 * frac;
    } else if (exp === 31) {
      out[i] = frac ? NaN : sign * Infinity;
    } else {
      out[i] = sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
    }
  }
  return out;
}

function b64ToFloat32(b64: string): Float32Array {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

function decodeHead(h: HeadWeights): DecodedHead {
  return {
    w1: b64ToFloat32(h.w1.b64),
    b1: b64ToFloat32(h.b1.b64),
    lnW: b64ToFloat32(h.ln_w.b64),
    lnB: b64ToFloat32(h.ln_b.b64),
    w2: b64ToFloat32(h.w2.b64),
    b2: b64ToFloat32(h.b2.b64),
    hiddenDim: h.w1.shape[0],
    inDim: h.w1.shape[1],
    outDim: h.w2.shape[0],
  };
}

function gelu(x: number): number {
  return 0.5 * x * (1 + Math.tanh(0.7978845608 * (x + 0.044715 * x * x * x)));
}

function runHead(head: DecodedHead, input: Float32Array): Float32Array {
  const { w1, b1, lnW, lnB, w2, b2, inDim, hiddenDim, outDim } = head;
  const h = new Float32Array(hiddenDim);

  // Linear1 + GELU
  for (let o = 0; o < hiddenDim; o++) {
    let sum = b1[o];
    const rowOff = o * inDim;
    for (let j = 0; j < inDim; j++) sum += w1[rowOff + j] * input[j];
    h[o] = gelu(sum);
  }

  // LayerNorm
  let mean = 0;
  for (let o = 0; o < hiddenDim; o++) mean += h[o];
  mean /= hiddenDim;
  let varSum = 0;
  for (let o = 0; o < hiddenDim; o++) {
    const d = h[o] - mean;
    varSum += d * d;
  }
  const invStd = 1 / Math.sqrt(varSum / hiddenDim + 1e-5);
  for (let o = 0; o < hiddenDim; o++) {
    h[o] = (h[o] - mean) * invStd * lnW[o] + lnB[o];
  }

  // Linear2 + L2 norm
  const out = new Float32Array(outDim);
  let normSq = 0;
  for (let o = 0; o < outDim; o++) {
    let sum = b2[o];
    const rowOff = o * hiddenDim;
    for (let j = 0; j < hiddenDim; j++) sum += w2[rowOff + j] * h[j];
    out[o] = sum;
    normSq += sum * sum;
  }
  const invNorm = 1 / Math.sqrt(Math.max(normSq, 1e-12));
  for (let o = 0; o < outDim; o++) out[o] *= invNorm;
  return out;
}

export function topKCosine(
  matrix: Float32Array,
  dim: number,
  query: Float32Array,
  k = 20,
  excludeIdx = -1
): { index: number; score: number }[] {
  const n = Math.floor(matrix.length / dim);
  const top: { index: number; score: number }[] = [];
  let minScore = -Infinity;

  for (let i = 0; i < n; i++) {
    if (i === excludeIdx) continue;
    const off = i * dim;
    let dot = 0;
    for (let j = 0; j < dim; j++) dot += matrix[off + j] * query[j];
    if (top.length < k || dot > minScore) {
      top.push({ index: i, score: dot });
      top.sort((a, b) => b.score - a.score);
      if (top.length > k) top.pop();
      minScore = top[top.length - 1].score;
    }
  }
  return top;
}

export class EmbeddingStore {
  photoMat: Float32Array | null = null;
  photoDim = 768;
  textMat: Float32Array | null = null;
  textDim = 384;
  alignedAudioMat: Float32Array | null = null;
  sharedDim = 256;
  textHead: DecodedHead | null = null;
  photoHead: DecodedHead | null = null;

  private textPipelinePromise: Promise<any> | null = null;
  textModelStatus: "idle" | "loading" | "ready" | "error" = "idle";

  async loadPhotoEmbeddings(dim: number): Promise<Float32Array> {
    if (this.photoMat) return this.photoMat;
    this.photoDim = dim;
    const res = await fetch("/data/photo_embeddings_fp16.bin");
    const buf = await res.arrayBuffer();
    this.photoMat = decodeFloat16Buffer(buf);
    return this.photoMat;
  }

  async loadTextAndAdapter(textDim: number): Promise<void> {
    this.textDim = textDim;
    const jobs: Promise<void>[] = [];
    if (!this.textMat) {
      jobs.push(
        fetch("/data/text_embeddings_fp16.bin")
          .then((r) => (r.ok ? r.arrayBuffer() : null))
          .then((buf) => {
            if (buf) this.textMat = decodeFloat16Buffer(buf);
          })
          .catch(() => {})
      );
    }
    if (!this.textHead) {
      jobs.push(
        fetch("/data/adapter_web.json")
          .then((r) => (r.ok ? r.json() : null))
          .then((w: WebAdapterWeights | null) => {
            if (w) {
              this.sharedDim = w.sharedDim;
              this.textHead = decodeHead(w.textProj);
              this.photoHead = decodeHead(w.photoProj);
            }
          })
          .catch(() => {})
      );
    }
    if (!this.alignedAudioMat) {
      jobs.push(
        fetch("/data/aligned_audio_256_fp16.bin")
          .then((r) => (r.ok ? r.arrayBuffer() : null))
          .then((buf) => {
            if (buf) this.alignedAudioMat = decodeFloat16Buffer(buf);
          })
          .catch(() => {})
      );
    }
    await Promise.all(jobs);
  }

  async encodeTextQuery(
    query: string,
    onStatus?: (s: "loading" | "ready" | "error") => void
  ): Promise<Float32Array | null> {
    try {
      if (!this.textPipelinePromise) {
        this.textModelStatus = "loading";
        onStatus?.("loading");
        this.textPipelinePromise = import("@huggingface/transformers").then(
          async ({ pipeline, env }) => {
            env.allowLocalModels = false;
            return pipeline("feature-extraction", "Xenova/bge-small-en-v1.5", {
              dtype: "q8",
            });
          }
        );
      }
      const extractor = await this.textPipelinePromise;
      this.textModelStatus = "ready";
      onStatus?.("ready");
      const out = await extractor(query, { pooling: "cls", normalize: true });
      return new Float32Array(out.data);
    } catch (e) {
      console.warn("[text-embed] Failed to run in-browser BGE model:", e);
      this.textPipelinePromise = null;
      this.textModelStatus = "error";
      onStatus?.("error");
      return null;
    }
  }

  /**
   * Search species by plain-English sound description using:
   *  - Contrastive adapter (TextProj -> 256-D aligned Perch audio space) when loaded
   *  - Direct BGE-small cosine similarity against species vocalization text
   */
  async searchBySoundDescription(
    query: string,
    textDim: number,
    k = 20,
    onStatus?: (s: "loading" | "ready" | "error") => void
  ): Promise<{ index: number; score: number }[] | null> {
    await this.loadTextAndAdapter(textDim);
    const qEmb = await this.encodeTextQuery(query, onStatus);
    if (!qEmb) return null;

    if (this.textHead && this.alignedAudioMat) {
      const projected = runHead(this.textHead, qEmb);
      return topKCosine(this.alignedAudioMat, this.sharedDim, projected, k);
    }
    if (this.textMat) {
      return topKCosine(this.textMat, this.textDim, qEmb, k);
    }
    return null;
  }

  /** Find visually similar birds using precomputed 768-D BioCLIP-2 embeddings */
  async searchVisuallySimilarToSpecies(
    speciesIdx: number,
    photoDim: number,
    k = 10
  ): Promise<{ index: number; score: number }[]> {
    const mat = await this.loadPhotoEmbeddings(photoDim);
    const off = speciesIdx * photoDim;
    const query = mat.subarray(off, off + photoDim);
    // Check if species actually has a photo embedding
    let norm = 0;
    for (let j = 0; j < photoDim; j++) norm += query[j] * query[j];
    if (norm < 1e-6) return [];
    return topKCosine(mat, photoDim, query, k, speciesIdx);
  }
}

export const embeddingStore = new EmbeddingStore();
