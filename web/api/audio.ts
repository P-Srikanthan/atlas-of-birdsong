import { Readable } from "node:stream";

/**
 * Vercel Serverless Function: Streaming, CORS-friendly Xeno-Canto audio proxy.
 * - Strictly allowlists https://xeno-canto.org/ URLs (no open proxy).
 * - Streams upstream chunks directly instead of buffering full MP3s into RAM
 *   so browser playback starts immediately on the first kilobytes.
 * - Forwards HTTP Range headers so iOS Safari and Android Chrome seeking works cleanly.
 * - Prevents Vercel Edge CDN from caching partial 206 byte-range probes under the full URL.
 */
export default async function handler(req: any, res: any) {
  if (req.method === "OPTIONS") {
    res.setHeader("Access-Control-Allow-Origin", "*");
    res.setHeader("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS");
    res.setHeader("Access-Control-Allow-Headers", "Range");
    return res.status(204).end();
  }

  const rawUrl = Array.isArray(req.query?.url) ? req.query.url[0] : req.query?.url;
  if (typeof rawUrl !== "string" || !rawUrl.startsWith("https://xeno-canto.org/")) {
    return res.status(400).send("Invalid audio URL");
  }

  try {
    const hasRange = typeof req.headers?.range === "string" && req.headers.range.length > 0;
    const upstreamHeaders: Record<string, string> = {
      "User-Agent": "AtlasOfBirdsong/1.0",
    };
    if (hasRange) {
      upstreamHeaders["Range"] = req.headers.range;
    }

    const upstream = await fetch(rawUrl, {
      method: req.method === "HEAD" ? "HEAD" : "GET",
      redirect: "follow",
      headers: upstreamHeaders,
    });

    if (!upstream.ok && upstream.status !== 206) {
      return res.status(upstream.status || 502).send("Upstream audio fetch failed");
    }

    const rawType = upstream.headers.get("content-type") || "";
    const contentType =
      !rawType || rawType.toLowerCase().includes("octet-stream") ? "audio/mpeg" : rawType;
    const contentLength = upstream.headers.get("content-length");
    const contentRange = upstream.headers.get("content-range");
    const acceptRanges = upstream.headers.get("accept-ranges") || "bytes";

    res.setHeader("Access-Control-Allow-Origin", "*");
    res.setHeader("Access-Control-Expose-Headers", "Content-Length, Content-Range, Accept-Ranges");
    res.setHeader("Vary", "Range");
    res.setHeader("Content-Type", contentType);
    res.setHeader("Accept-Ranges", acceptRanges);
    if (contentLength) {
      res.setHeader("Content-Length", contentLength);
    }
    if (contentRange) {
      res.setHeader("Content-Range", contentRange);
    }

    // Never share-cache partial 206 Range probes (breaks iOS Safari bytes=0-1 handshake)
    if (hasRange || upstream.status === 206) {
      res.setHeader("Cache-Control", "private, no-store");
    } else {
      res.setHeader("Cache-Control", "public, max-age=3600, s-maxage=86400, stale-while-revalidate=604800");
    }

    res.status(upstream.status === 206 ? 206 : 200);

    if (req.method === "HEAD" || !upstream.body) {
      return res.end();
    }

    const nodeStream = Readable.fromWeb(upstream.body as any);
    nodeStream.on("error", () => {
      if (!res.writableEnded) res.end();
    });
    nodeStream.pipe(res);
  } catch {
    if (!res.headersSent) {
      return res.status(502).send("Audio proxy error");
    }
    res.end();
  }
}
