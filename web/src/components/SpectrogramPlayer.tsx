import React, { useCallback, useEffect, useRef, useState } from "react";
import { Pause, Play, Volume2, RotateCcw, Crosshair } from "lucide-react";
import { formatLicense } from "../formatters";

interface Props {
  url: string;
  startSec?: number;
  attribution?: string;
  license?: string;
  autoPlay?: boolean;
}

const CSS_W = 330;
const CSS_H = 78;

function detectMobileBrowser(): boolean {
  if (typeof navigator === "undefined") return false;
  const ua = navigator.userAgent || "";
  if (/Android|iPhone|iPad|iPod|Mobile|webOS|BlackBerry|IEMobile|Opera Mini/i.test(ua)) {
    return true;
  }
  // iPadOS 13+ reports Macintosh UA with multi-touch
  if (/Macintosh/i.test(ua) && navigator.maxTouchPoints > 1) {
    return true;
  }
  return false;
}

export const SpectrogramPlayer: React.FC<Props> = ({
  url,
  startSec = 0,
  attribution,
  license,
  autoPlay = false,
}) => {
  const isMobileRef = useRef<boolean>(detectMobileBrowser());
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const sourceConnectedRef = useRef(false);
  const rafRef = useRef<number>(0);
  const pendingSeekRef = useRef<number | null>(null);

  const [playing, setPlaying] = useState(false);
  const [hasPlayed, setHasPlayed] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const clearCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const g = canvas.getContext("2d");
    if (!g) return;
    const w = canvas.width;
    const h = canvas.height;
    g.fillStyle = "#151412";
    g.fillRect(0, 0, w, h);

    // Subtle horizontal frequency reference gridlines so idle canvas looks intentional
    g.save();
    g.strokeStyle = "rgba(245, 241, 232, 0.08)";
    g.lineWidth = 1;
    g.setLineDash([4, 4]);
    for (const frac of [0.25, 0.5, 0.75]) {
      const y = Math.round(h * frac) + 0.5;
      g.beginPath();
      g.moveTo(0, y);
      g.lineTo(w, y);
      g.stroke();
    }
    g.restore();
  }, []);

  // HiDPI canvas setup + clean AudioContext teardown on unmount
  useEffect(() => {
    const canvas = canvasRef.current;
    if (canvas) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(CSS_W * dpr);
      canvas.height = Math.round(CSS_H * dpr);
      clearCanvas();
    }
    return () => {
      cancelAnimationFrame(rafRef.current);
      if (ctxRef.current) {
        ctxRef.current.close().catch(() => {});
        ctxRef.current = null;
        analyserRef.current = null;
        sourceConnectedRef.current = false;
      }
    };
  }, [clearCanvas]);

  // Synchronous Web Audio setup for desktop only.
  // Mobile (iOS Safari, Chrome on iOS, Android) uses native <audio> directly so audio
  // plays reliably even when the iPhone hardware silent switch is on and avoids WebKit
  // MediaElementAudioSourceNode silence/stalling bugs.
  const connectDesktopAnalyserSync = useCallback(() => {
    if (isMobileRef.current || !audioRef.current) return;
    try {
      const AudioCtx = window.AudioContext || (window as any).webkitAudioContext;
      if (!AudioCtx) return;
      const actx = ctxRef.current || new AudioCtx();
      ctxRef.current = actx;
      if (actx.state === "suspended") {
        actx.resume().catch(() => {});
      }
      if (!sourceConnectedRef.current) {
        const analyser = actx.createAnalyser();
        analyser.fftSize = 1024;
        analyser.smoothingTimeConstant = 0.55;
        const src = actx.createMediaElementSource(audioRef.current);
        src.connect(analyser);
        analyser.connect(actx.destination);
        analyserRef.current = analyser;
        sourceConnectedRef.current = true;
      }
    } catch {
      // Fall back to native <audio> output so user always hears sound
    }
  }, []);

  const applyPendingSeek = useCallback((el: HTMLAudioElement) => {
    if (pendingSeekRef.current === null) return;
    const target = pendingSeekRef.current;
    if (!isFinite(el.duration) || el.duration <= 0) return;
    if (el.duration > target + 1) {
      try {
        el.currentTime = target;
        setCurrentTime(target);
      } catch {
        // Ignore if browser is not yet seekable
      }
    }
    pendingSeekRef.current = null;
  }, []);

  const proxiedUrl =
    url && url.startsWith("https://xeno-canto.org/")
      ? `/api/audio?url=${encodeURIComponent(url)}`
      : url;

  // Reset UI & queue Perch 5s seek when URL changes
  useEffect(() => {
    setPlaying(false);
    setHasPlayed(false);
    setCurrentTime(0);
    setDuration(0);
    setError(null);
    pendingSeekRef.current = startSec > 0 ? startSec : null;
    clearCanvas();

    const audio = audioRef.current;
    if (!audio) return;
    audio.pause();
    audio.muted = false;
    audio.volume = 1.0;
    if (proxiedUrl) {
      audio.load();
    }
  }, [proxiedUrl, startSec, clearCanvas]);

  // Real-time HiDPI FFT scrolling spectrogram loop (desktop) + live acoustic pulse (mobile native audio)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const g = canvas.getContext("2d");
    if (!g) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const stepPx = Math.max(2, Math.round(2 * dpr));
    let bins = new Uint8Array(512);
    let tick = 0;

    const draw = () => {
      rafRef.current = requestAnimationFrame(draw);
      if (!playing) return;

      const w = canvas.width;
      const h = canvas.height;
      const analyser = analyserRef.current;

      if (analyser) {
        g.drawImage(canvas, stepPx, 0, w - stepPx, h, 0, 0, w - stepPx, h);
        if (bins.length !== analyser.frequencyBinCount) {
          bins = new Uint8Array(analyser.frequencyBinCount);
        }
        analyser.getByteFrequencyData(bins);
        const nyquist = (ctxRef.current?.sampleRate || 48000) / 2;
        const maxFreqHz = 12000;
        const maxBin = Math.min(
          bins.length - 1,
          Math.max(16, Math.round((maxFreqHz / nyquist) * bins.length))
        );

        for (let y = 0; y < h; y++) {
          const binIdx = Math.min(maxBin, Math.floor(((h - 1 - y) / h) * maxBin));
          const val = bins[binIdx] / 255;
          if (val < 0.03) {
            g.fillStyle = "#151412";
          } else {
            const r = Math.min(255, Math.floor(21 + val * 234));
            const gr = Math.min(255, Math.floor(20 + Math.pow(val, 1.45) * 205));
            const b = Math.min(255, Math.floor(18 + Math.pow(val, 2.2) * 165));
            g.fillStyle = `rgb(${r},${gr},${b})`;
          }
          g.fillRect(w - stepPx, y, stepPx, 1);
        }
      } else {
        // Mobile native playback visual: smooth animated amber harmonic bars
        tick += 0.08;
        g.fillStyle = "#151412";
        g.fillRect(0, 0, w, h);

        const barCount = 36;
        const padX = Math.round(44 * dpr);
        const usableW = Math.max(40, w - padX - Math.round(12 * dpr));
        const barStep = usableW / barCount;
        const barW = Math.max(2, Math.floor(barStep * 0.56));
        const midY = h / 2;

        for (let i = 0; i < barCount; i++) {
          const phase = tick + i * 0.42;
          const amp =
            0.22 +
            0.42 * Math.abs(Math.sin(phase)) * (0.65 + 0.35 * Math.cos(tick * 0.7 - i * 0.25));
          const barH = Math.max(4 * dpr, amp * (h * 0.72));
          const x = padX + i * barStep;
          g.fillStyle = `rgba(217, 119, 6, ${0.45 + amp * 0.5})`;
          g.fillRect(x, midY - barH / 2, barW, barH);
        }
      }
    };

    rafRef.current = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(rafRef.current);
  }, [playing]);

  const startPlaybackSync = useCallback(
    (el: HTMLAudioElement) => {
      setError(null);
      connectDesktopAnalyserSync();
      const playPromise = el.play();
      if (playPromise && typeof playPromise.then === "function") {
        playPromise
          .then(() => {
            setPlaying(true);
            setHasPlayed(true);
          })
          .catch((err: any) => {
            if (err?.name === "AbortError") return;
            if (err?.name === "NotAllowedError") {
              setError("Tap Play to listen");
            } else {
              setError("Audio stream unavailable");
            }
            setPlaying(false);
          });
      }
    },
    [connectDesktopAnalyserSync]
  );

  const togglePlay = useCallback(() => {
    const audio = audioRef.current;
    if (!audio) return;
    if (playing) {
      audio.pause();
      setPlaying(false);
    } else {
      startPlaybackSync(audio);
    }
  }, [playing, startPlaybackSync]);

  const jumpToPerchWindow = useCallback(() => {
    const audio = audioRef.current;
    if (!audio) return;
    const target = duration > 0 ? Math.max(0, Math.min(startSec, Math.max(0, duration - 1))) : startSec;
    try {
      audio.currentTime = target;
      setCurrentTime(target);
      pendingSeekRef.current = null;
    } catch {
      pendingSeekRef.current = target;
    }
    startPlaybackSync(audio);
  }, [startSec, duration, startPlaybackSync]);

  const replayFromStart = useCallback(() => {
    const audio = audioRef.current;
    if (!audio) return;
    pendingSeekRef.current = null;
    try {
      audio.currentTime = 0;
      setCurrentTime(0);
    } catch {
      // Ignore if not yet seekable
    }
    startPlaybackSync(audio);
  }, [startPlaybackSync]);

  // Spacebar toggles play/pause when not typing in an input
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code !== "Space") return;
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || tag === "BUTTON") return;
      e.preventDefault();
      togglePlay();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [togglePlay]);

  const fmt = (s: number) => {
    if (!isFinite(s) || s < 0) return "0:00";
    const m = Math.floor(s / 60);
    const sec = Math.floor(s % 60);
    return `${m}:${sec.toString().padStart(2, "0")}`;
  };

  const winLeftPct = duration > 0 ? Math.min(100, (startSec / duration) * 100) : 0;
  const winWidthPct = duration > 0 ? Math.min(100 - winLeftPct, (5 / duration) * 100) : 0;

  return (
    <div className="spec-player">
      <audio
        ref={audioRef}
        src={proxiedUrl}
        crossOrigin={isMobileRef.current ? undefined : "anonymous"}
        preload={isMobileRef.current ? "metadata" : "auto"}
        playsInline
        onLoadedMetadata={(e) => {
          const el = e.currentTarget;
          setDuration(el.duration || 0);
          applyPendingSeek(el);
          // Mobile browsers block non-gesture autoplay; let mobile users tap Play cleanly
          if (autoPlay && !isMobileRef.current) {
            connectDesktopAnalyserSync();
            el.play().catch(() => {});
          }
        }}
        onCanPlay={(e) => {
          applyPendingSeek(e.currentTarget);
        }}
        onPlaying={(e) => {
          applyPendingSeek(e.currentTarget);
          setPlaying(true);
          setHasPlayed(true);
        }}
        onPause={() => setPlaying(false)}
        onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
        onEnded={() => setPlaying(false)}
        onError={() => {
          setError("Recording unavailable");
          setPlaying(false);
        }}
      />

      <div className="spec-canvas-wrap">
        <canvas ref={canvasRef} className="spec-canvas" />
        <div className="spec-freq-labels">
          <span>12 kHz</span>
          <span>6 kHz</span>
          <span>0 kHz</span>
        </div>
        {!playing && !hasPlayed && !error && (
          <button
            type="button"
            className="spec-idle-overlay"
            onClick={togglePlay}
            aria-label="Play recording to view live spectrogram"
          >
            <span className="spec-idle-bars" aria-hidden="true">
              <span />
              <span />
              <span />
              <span />
              <span />
            </span>
            <span>{isMobileRef.current ? "Tap to listen" : "Play for live spectrogram"}</span>
          </button>
        )}
        {startSec > 0 && (
          <button
            type="button"
            className="spec-window-badge"
            onClick={jumpToPerchWindow}
            title="Jump to the 5-second segment embedded by Perch 2.0"
          >
            <Crosshair size={10} /> Perch 5s @ {startSec.toFixed(0)}s
          </button>
        )}
      </div>

      <div className="spec-controls">
        <button
          type="button"
          className="spec-play-btn"
          onClick={togglePlay}
          aria-label={playing ? "Pause audio" : "Play audio"}
          title={playing ? "Pause (Space)" : "Play (Space)"}
        >
          {playing ? <Pause size={15} /> : <Play size={15} />}
        </button>
        <button
          type="button"
          className="spec-icon-btn"
          onClick={replayFromStart}
          aria-label="Play from start"
          title="Play from 0:00"
        >
          <RotateCcw size={13} />
        </button>

        <div className="spec-scrubber-wrap">
          {duration > 0 && winWidthPct > 0 && (
            <div
              className="spec-win-highlight"
              style={{ left: `${winLeftPct}%`, width: `${Math.max(3, winWidthPct)}%` }}
              title={`Perch 2.0 5s window (${startSec.toFixed(0)}s-${(startSec + 5).toFixed(0)}s)`}
            />
          )}
          <input
            type="range"
            aria-label="Audio playback position"
            min={0}
            max={duration || 1}
            step={0.1}
            value={Math.min(currentTime, duration || 1)}
            onChange={(e) => {
              const t = Number(e.target.value);
              if (audioRef.current) {
                try {
                  audioRef.current.currentTime = t;
                } catch {
                  // Ignore if not yet seekable
                }
              }
              setCurrentTime(t);
            }}
            className="spec-scrubber"
          />
        </div>

        <span className="spec-time">
          {fmt(currentTime)} / {duration > 0 ? fmt(duration) : "--:--"}
        </span>
      </div>

      {error && <div className="spec-error">{error}</div>}
      {(attribution || license) && (
        <div className="spec-attr">
          <Volume2 size={11} />
          <span className="spec-attr-text">{attribution || "Xeno-Canto"}</span>
          {license && <span className="spec-lic">{formatLicense(license)}</span>}
        </div>
      )}
    </div>
  );
};
