import { Readable } from "node:stream";

/**
 * Vercel Serverless Function: Streaming, CORS-friendly Xeno-Canto audio proxy.
 * - Strictly allowlists https://xeno-canto.org/ URLs (no open proxy).
 * - Streams upstream chunks directly instead of buffering full MP3s into RAM
 *   so browser playback starts immediately on the first kilobytes.
 * - Forwards HTTP Range headers so seeking to the 5-second window is fast.
 * - Sets CDN Cache-Control (s-maxage=86400) so Vercel Edge caches repeated listens.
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
    const upstreamHeaders: Record<string, string> = {
      "User-Agent": "AtlasOfBirdsong/1.0",
    };
    if (typeof req.headers?.range === "string") {
      upstreamHeaders["Range"] = req.headers.range;
    }

    const upstream = await fetch(rawUrl, {
      redirect: "follow",
      headers: upstreamHeaders,
    });

    if (!upstream.ok && upstream.status !== 206) {
      return res.status(upstream.status || 502).send("Upstream audio fetch failed");
    }

    const contentType = upstream.headers.get("content-type") || "audio/mpeg";
    const contentLength = upstream.headers.get("content-length");
    const contentRange = upstream.headers.get("content-range");
    const acceptRanges = upstream.headers.get("accept-ranges") || "bytes";

    res.setHeader("Access-Control-Allow-Origin", "*");
    res.setHeader("Access-Control-Expose-Headers", "Content-Length, Content-Range, Accept-Ranges");
    res.setHeader("Content-Type", contentType);
    res.setHeader("Accept-Ranges", acceptRanges);
    if (contentLength) {
      res.setHeader("Content-Length", contentLength);
    }
    if (contentRange) {
      res.setHeader("Content-Range", contentRange);
    }
    // Cache at Vercel Edge CDN for 24h (browser for 1h) so repeat listens never hit Xeno-Canto
    res.setHeader("Cache-Control", "public, max-age=3600, s-maxage=86400, stale-while-revalidate=604800");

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
