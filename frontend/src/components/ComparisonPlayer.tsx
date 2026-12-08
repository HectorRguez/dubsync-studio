import { useEffect, useRef, useState } from "react";
import {
  Captions,
  Columns2,
  Download,
  FileText,
  Music2,
  Pause,
  Play,
  RotateCcw,
  SplitSquareHorizontal,
  Volume2,
  VolumeX,
} from "lucide-react";
import { resolveArtifactUrl } from "../api";
import type { JobRecord } from "../types";

interface ComparisonPlayerProps {
  job: JobRecord;
}

type ViewMode = "side-by-side" | "ab";
type ActiveTrack = "dubbed" | "original";

function formatTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export function ComparisonPlayer({ job }: ComparisonPlayerProps) {
  const originalRef = useRef<HTMLVideoElement | null>(null);
  const dubbedRef = useRef<HTMLVideoElement | null>(null);

  const [viewMode, setViewMode] = useState<ViewMode>("side-by-side");
  const [activeTrack, setActiveTrack] = useState<ActiveTrack>("dubbed");
  const [playing, setPlaying] = useState(false);
  const [muted, setMuted] = useState(false);
  const [captionsEnabled, setCaptionsEnabled] = useState(true);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);

  const stableUrlsRef = useRef<{ jobId: string; map: Record<string, string> }>({
    jobId: job.id,
    map: {},
  });
  if (stableUrlsRef.current.jobId !== job.id) {
    stableUrlsRef.current = { jobId: job.id, map: {} };
  }
  const stableUrl = (name: string): string | undefined => {
    const existing = stableUrlsRef.current.map[name];
    if (existing) return existing;
    const resolved = resolveArtifactUrl(job, name);
    if (resolved) {
      stableUrlsRef.current.map[name] = resolved;
    }
    return resolved;
  };

  const sourceUrl = stableUrl("source.mp4");
  const dubbedUrl = stableUrl("final_dubbed.mp4");
  const dubbedAudioUrl = stableUrl("dubbed_audio.wav");
  const bgStemUrl = stableUrl("bg_stem.wav");
  const targetSrtUrl = stableUrl("subtitles_target.srt");
  const targetVttUrl = stableUrl("subtitles_target.vtt");
  const sourceSrtUrl = stableUrl("subtitles_source.srt");
  const sourceVttUrl = stableUrl("subtitles_source.vtt");

  const syncCaptionTracks = (enabled: boolean) => {
    for (const el of [dubbedRef.current, originalRef.current]) {
      if (!el?.textTracks) continue;
      for (let i = 0; i < el.textTracks.length; i += 1) {
        el.textTracks[i].mode = enabled ? "showing" : "hidden";
      }
    }
  };

  // Reset player state when switching jobs
  useEffect(() => {
    setPlaying(false);
    setCurrentTime(0);
    setDuration(0);
    setActiveTrack("dubbed");
    setCaptionsEnabled(Boolean(targetVttUrl));
  }, [job.id, targetVttUrl]);

  // Keep WebVTT caption visibility synchronized with the CC toggle button
  useEffect(() => {
    syncCaptionTracks(captionsEnabled);
  }, [captionsEnabled, targetVttUrl, sourceVttUrl, viewMode]);

  // Keep mute state synced so only the active audio track is audible (never double audio)
  useEffect(() => {
    if (originalRef.current) {
      originalRef.current.muted = muted || activeTrack !== "original";
    }
    if (dubbedRef.current) {
      dubbedRef.current.muted = muted || activeTrack !== "dubbed";
    }
  }, [muted, activeTrack, viewMode]);

  if (!sourceUrl || !dubbedUrl) {
    return null;
  }

  const togglePlay = async () => {
    const v1 = originalRef.current;
    const v2 = dubbedRef.current;
    if (!v1 || !v2) return;

    if (playing) {
      v1.pause();
      v2.pause();
      setPlaying(false);
    } else {
      const t = v2.currentTime;
      if (Math.abs(v1.currentTime - t) > 0.05) {
        v1.currentTime = t;
      }
      try {
        await Promise.all([v1.play(), v2.play()]);
        setPlaying(true);
      } catch {
        setPlaying(false);
      }
    }
  };

  const handleSeek = (nextTime: number) => {
    setCurrentTime(nextTime);
    if (originalRef.current) originalRef.current.currentTime = nextTime;
    if (dubbedRef.current) dubbedRef.current.currentTime = nextTime;
  };

  const handleRestart = () => {
    handleSeek(0);
  };

  const handleTimeUpdate = () => {
    const leader = dubbedRef.current;
    const follower = originalRef.current;
    if (!leader) return;
    setCurrentTime(leader.currentTime);
    if (follower && Math.abs(follower.currentTime - leader.currentTime) > 0.12) {
      follower.currentTime = leader.currentTime;
    }
  };

  return (
    <section className="studio-card p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-white">
            Original vs. Dubbed Comparison
          </h2>
          <p className="text-xs text-slate-400">
            Frame-synced playback &middot; Instant A/B audio &amp; lip-sync inspection
          </p>
        </div>

        {/* View Mode + Audio Track Switcher */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-lg border border-studio-border bg-studio-bg p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setViewMode("side-by-side")}
              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 font-medium transition ${
                viewMode === "side-by-side"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              <Columns2 className="h-3.5 w-3.5" />
              Side-by-Side
            </button>
            <button
              type="button"
              onClick={() => setViewMode("ab")}
              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 font-medium transition ${
                viewMode === "ab"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              <SplitSquareHorizontal className="h-3.5 w-3.5" />
              A/B Toggle
            </button>
          </div>

          <div className="inline-flex rounded-lg border border-studio-border bg-studio-bg p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setActiveTrack("original")}
              className={`rounded-md px-2.5 py-1 font-medium transition ${
                activeTrack === "original"
                  ? "bg-slate-700 text-white"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              A: Original
            </button>
            <button
              type="button"
              onClick={() => setActiveTrack("dubbed")}
              className={`rounded-md px-2.5 py-1 font-medium transition ${
                activeTrack === "dubbed"
                  ? "bg-emerald-600 text-white"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              B: Dubbed ({job.options.target_lang.toUpperCase()})
            </button>
          </div>
        </div>
      </div>

      {/* Video Viewports */}
      <div
        className={
          viewMode === "side-by-side"
            ? "grid grid-cols-1 gap-3 md:grid-cols-2"
            : "relative"
        }
      >
        {/* Original Video */}
        <div
          className={`relative overflow-hidden rounded-xl border bg-black ${
            activeTrack === "original"
              ? "border-indigo-400/70 ring-1 ring-indigo-500/30"
              : "border-studio-border"
          } ${viewMode === "ab" && activeTrack !== "original" ? "hidden" : "block"}`}
        >
          <span className="absolute left-3 top-3 z-10 rounded-md bg-black/70 px-2 py-0.5 text-[11px] font-medium text-slate-200 backdrop-blur">
            Original ({job.options.source_lang.toUpperCase()})
            {activeTrack === "original" && " · Audio Active"}
          </span>
          <video
            ref={originalRef}
            src={sourceUrl}
            crossOrigin="anonymous"
            playsInline
            preload="metadata"
            onClick={() => void togglePlay()}
            onLoadedMetadata={() => syncCaptionTracks(captionsEnabled)}
            className="aspect-video w-full cursor-pointer object-contain bg-black"
          >
            {sourceVttUrl && (
              <track
                kind="subtitles"
                src={sourceVttUrl}
                srcLang={job.options.source_lang}
                label={`Source (${job.options.source_lang.toUpperCase()})`}
              />
            )}
          </video>
        </div>

        {/* Dubbed Video */}
        <div
          className={`relative overflow-hidden rounded-xl border bg-black ${
            activeTrack === "dubbed"
              ? "border-emerald-500/70 ring-1 ring-emerald-500/30"
              : "border-studio-border"
          } ${viewMode === "ab" && activeTrack !== "dubbed" ? "hidden" : "block"}`}
        >
          <span className="absolute left-3 top-3 z-10 rounded-md bg-emerald-950/80 px-2 py-0.5 text-[11px] font-medium text-emerald-200 backdrop-blur">
            Dubbed ({job.options.target_lang.toUpperCase()})
            {activeTrack === "dubbed" && " · Audio Active"}
          </span>
          <video
            ref={dubbedRef}
            src={dubbedUrl}
            crossOrigin="anonymous"
            playsInline
            preload="metadata"
            onClick={() => void togglePlay()}
            onLoadedMetadata={(e) => {
              setDuration(e.currentTarget.duration || 0);
              syncCaptionTracks(captionsEnabled);
            }}
            onTimeUpdate={handleTimeUpdate}
            onEnded={() => setPlaying(false)}
            className="aspect-video w-full cursor-pointer object-contain bg-black"
          >
            {targetVttUrl && (
              <track
                kind="subtitles"
                src={targetVttUrl}
                srcLang={job.options.target_lang}
                label={`Dubbed (${job.options.target_lang.toUpperCase()})`}
                default
              />
            )}
          </video>
        </div>
      </div>

      {/* Synced Transport Bar */}
      <div className="flex flex-wrap items-center gap-3 rounded-xl border border-studio-border bg-studio-bg px-3.5 py-2.5">
        <button
          type="button"
          onClick={() => void togglePlay()}
          className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600 text-white transition hover:bg-indigo-500"
          aria-label={playing ? "Pause comparison video" : "Play comparison video"}
          title={playing ? "Pause" : "Play"}
        >
          {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
        </button>

        <button
          type="button"
          onClick={handleRestart}
          className="rounded-lg p-1.5 text-slate-400 transition hover:bg-studio-elevated hover:text-white"
          title="Restart from 0:00"
        >
          <RotateCcw className="h-4 w-4" />
        </button>

        <span className="font-mono text-xs text-slate-300">
          {formatTime(currentTime)}
        </span>

        <input
          type="range"
          min={0}
          max={duration || 1}
          step={0.05}
          value={Math.min(currentTime, duration || 1)}
          onChange={(e) => handleSeek(Number(e.target.value))}
          className="h-1.5 flex-1 accent-indigo-500"
        />

        <span className="font-mono text-xs text-slate-500">
          {formatTime(duration)}
        </span>

        {targetVttUrl && (
          <button
            type="button"
            onClick={() => setCaptionsEnabled((prev) => !prev)}
            aria-pressed={captionsEnabled}
            className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 text-xs font-semibold transition ${
              captionsEnabled
                ? "bg-indigo-600 text-white hover:bg-indigo-500"
                : "border border-studio-border bg-studio-elevated text-slate-400 hover:text-white"
            }`}
            title={captionsEnabled ? "Hide WebVTT Subtitles (CC)" : "Show WebVTT Subtitles (CC)"}
          >
            <Captions className="h-3.5 w-3.5" />
            CC
          </button>
        )}

        <button
          type="button"
          onClick={() => setMuted((m) => !m)}
          className="rounded-lg p-1.5 text-slate-400 transition hover:bg-studio-elevated hover:text-white"
          title={muted ? "Unmute" : "Mute"}
        >
          {muted ? <VolumeX className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
        </button>
      </div>

      {/* Downloads */}
      <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
        <div className="flex flex-wrap items-center gap-2">
          <a
            href={dubbedUrl}
            target="_blank"
            rel="noopener noreferrer"
            download={`dubsync_${job.id}_${job.options.target_lang}.mp4`}
            className="inline-flex items-center gap-2 rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-emerald-500"
          >
            <Download className="h-3.5 w-3.5" />
            Download Final MP4 (44.1 kHz Stereo)
          </a>

          {dubbedAudioUrl && (
            <a
              href={dubbedAudioUrl}
              target="_blank"
              rel="noopener noreferrer"
              download={`dubsync_${job.id}_dubbed_audio.wav`}
              className="inline-flex items-center gap-2 rounded-lg border border-studio-border bg-studio-elevated px-3.5 py-2 text-xs font-medium text-slate-200 transition hover:border-slate-500 hover:text-white"
            >
              <Music2 className="h-3.5 w-3.5 text-indigo-400" />
              Dubbed Audio WAV
            </a>
          )}

          {bgStemUrl && (
            <a
              href={bgStemUrl}
              target="_blank"
              rel="noopener noreferrer"
              download={`dubsync_${job.id}_room_tone.wav`}
              className="inline-flex items-center gap-2 rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-xs font-medium text-slate-400 transition hover:border-slate-500 hover:text-slate-200"
            >
              Room-Tone Stem
            </a>
          )}

          {targetSrtUrl && (
            <a
              href={targetSrtUrl}
              target="_blank"
              rel="noopener noreferrer"
              download={`dubsync_${job.id}_${job.options.target_lang}.srt`}
              className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-500/40 bg-indigo-500/10 px-3 py-2 text-xs font-medium text-indigo-200 transition hover:border-indigo-400 hover:text-white"
            >
              <FileText className="h-3.5 w-3.5 text-indigo-400" />
              Target .srt
            </a>
          )}

          {targetVttUrl && (
            <a
              href={targetVttUrl}
              target="_blank"
              rel="noopener noreferrer"
              download={`dubsync_${job.id}_${job.options.target_lang}.vtt`}
              className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-500/40 bg-indigo-500/10 px-3 py-2 text-xs font-medium text-indigo-200 transition hover:border-indigo-400 hover:text-white"
            >
              <FileText className="h-3.5 w-3.5 text-indigo-400" />
              Target .vtt
            </a>
          )}

          {sourceSrtUrl && (
            <a
              href={sourceSrtUrl}
              target="_blank"
              rel="noopener noreferrer"
              download={`dubsync_${job.id}_${job.options.source_lang}_source.srt`}
              className="inline-flex items-center gap-1.5 rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-xs font-medium text-slate-300 transition hover:border-slate-500 hover:text-white"
            >
              <FileText className="h-3.5 w-3.5 text-slate-400" />
              Source .srt
            </a>
          )}
        </div>
      </div>
    </section>
  );
}
