import { defineConfig, Plugin } from "vite";
import react from "@vitejs/plugin-react";

/**
 * Local CORS-friendly audio proxy with tiny in-memory LRU cache and exact HTTP Range
 * (206 Partial Content) slicing so seeking to Perch's 5s window and scrubbing are instant
 * and never stall on upstream Xeno-Canto redirects.
 */
function xenoCantoAudioProxy(): Plugin {
  const cache = new Map<string, { buf: Buffer; contentType: string }>();
  const MAX_CACHE = 25;

  const middleware = async (req: any, res: any, next: any) => {
    if (!req.url?.startsWith("/api/audio?")) return next();
    try {
      const parsed = new URL(req.url, "http://localhost");
      const target = parsed.searchParams.get("url");
      if (!target || !target.startsWith("https://xeno-canto.org/")) {
        res.statusCode = 400;
        res.end("Invalid audio URL");
        return;
      }

      let entry = cache.get(target);
      if (!entry) {
        const upstream = await fetch(target, {
          redirect: "follow",
          headers: { "User-Agent": "AtlasOfBirdsong/1.0" },
        });
        if (!upstream.ok) {
          res.statusCode = upstream.status || 502;
          res.end("Upstream audio fetch failed");
          return;
        }
        const buf = Buffer.from(await upstream.arrayBuffer());
        const contentType = upstream.headers.get("content-type") || "audio/mpeg";
        entry = { buf, contentType };
        cache.set(target, entry);
        if (cache.size > MAX_CACHE) {
          const oldest = cache.keys().next().value;
          if (oldest) cache.delete(oldest);
        }
      }

      const { buf, contentType } = entry;
      const total = buf.length;

      res.setHeader("Access-Control-Allow-Origin", "*");
      res.setHeader("Access-Control-Expose-Headers", "Content-Length, Content-Range, Accept-Ranges");
      res.setHeader("Content-Type", contentType);
      res.setHeader("Accept-Ranges", "bytes");
      res.setHeader("Cache-Control", "public, max-age=3600");

      const range = req.headers.range as string | undefined;
      if (range && range.startsWith("bytes=")) {
        const [startStr, endStr] = range.replace("bytes=", "").split("-");
        const start = startStr ? parseInt(startStr, 10) : 0;
        const end = endStr ? Math.min(parseInt(endStr, 10), total - 1) : total - 1;
        if (isNaN(start) || isNaN(end) || start > end || start >= total) {
          res.statusCode = 416;
          res.setHeader("Content-Range", `bytes */${total}`);
          res.end();
          return;
        }
        const chunk = buf.subarray(start, end + 1);
        res.statusCode = 206;
        res.setHeader("Content-Range", `bytes ${start}-${end}/${total}`);
        res.setHeader("Content-Length", String(chunk.length));
        res.end(chunk);
        return;
      }

      res.statusCode = 200;
      res.setHeader("Content-Length", String(total));
      res.end(buf);
    } catch {
      if (!res.headersSent) {
        res.statusCode = 502;
        res.end("Audio proxy error");
      }
    }
  };

  return {
    name: "xeno-canto-audio-proxy",
    configureServer(server) {
      server.middlewares.use(middleware);
    },
    configurePreviewServer(server) {
      server.middlewares.use(middleware);
    },
  };
}

export default defineConfig({
  plugins: [react(), xenoCantoAudioProxy()],
  server: {
    port: 5173,
    host: true,
  },
  build: {
    target: "es2022",
  },
});
