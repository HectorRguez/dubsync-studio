import { useEffect, useRef, useState, type CSSProperties } from "react";
import {
  Captions,
  CaptionsOff,
  Columns2,
  Download,
  Pause,
  Play,
  RectangleHorizontal,
  RotateCcw,
  Volume2,
  VolumeX,
} from "lucide-react";
import { resolveArtifactUrl } from "../../api";
import { formatClock, languageName } from "../../lib/format";
import type { JobRecord, LanguageOption } from "../../types";
import { AudioPlayer } from "../ui/AudioPlayer";

interface CompareViewProps {
  job: JobRecord;
  languages: LanguageOption[];
  onEditScript: () => void;
}

type ViewMode = "side-by-side" | "ab";
interface DownloadFile {
  href: string;
  name: string;
  note: string;
}

/** Drops lip-sync position markers and inline tags, leaving only the spoken words. */
function cleanCaption(text: string): string {
  return text
    .replace(/<[^>]+>/g, "")
    .replace(/\[(?:LEFT|RIGHT|CENTER|CENTRE|SPEAKER[_ ]?\d+)\]\s*/gi, "")
    .trim();
}

type ActiveTrack = "dubbed" | "original";

/** Step 4: the screening room. Original and dub, locked together, one audible at a time. */
export function CompareView({ job, languages, onEditScript }: CompareViewProps) {
  const originalRef = useRef<HTMLVideoElement | null>(null);
  const dubbedRef = useRef<HTMLVideoElement | null>(null);

  const [viewMode, setViewMode] = useState<ViewMode>("side-by-side");
  const [activeTrack, setActiveTrack] = useState<ActiveTrack>("dubbed");
  const [playing, setPlaying] = useState(false);
  const [muted, setMuted] = useState(false);
  const [captionsEnabled, setCaptionsEnabled] = useState(true);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [captionText, setCaptionText] = useState<Record<ActiveTrack, string>>({ original: "", dubbed: "" });

  // Signed media addresses change on every poll. Remember the first one per file so a
  // refresh never swaps a <video> source out from under the viewer mid-playback.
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
    if (resolved) stableUrlsRef.current.map[name] = resolved;
    return resolved;
  };

  const sourceUrl = stableUrl("source.mp4");
  const dubbedUrl = stableUrl("final_dubbed.mp4");
  const dubbedAudioUrl = stableUrl("dubbed_audio.wav");
  const vocalsUrl = stableUrl("vocals_stem.wav");
  const bgStemUrl = stableUrl("bg_stem.wav");
  const targetSrtUrl = stableUrl("subtitles_target.srt");
  const targetVttUrl = stableUrl("subtitles_target.vtt");
  const sourceSrtUrl = stableUrl("subtitles_source.srt");
  const sourceVttUrl = stableUrl("subtitles_source.vtt");

  // Subtitle files carry who-is-where markers such as [LEFT] for the lip-sync step.
  // The picture draws its own captions so viewers only ever read the spoken words.
  const readCaptions = () => {
    const next: Record<ActiveTrack, string> = { original: "", dubbed: "" };
    const sources: [ActiveTrack, HTMLVideoElement | null][] = [
      ["original", originalRef.current],
      ["dubbed", dubbedRef.current],
    ];
    for (const [key, el] of sources) {
      const track = el?.textTracks?.[0];
      if (!track) continue;
      if (track.mode !== "hidden") track.mode = "hidden";
      const cues = track.activeCues;
      const lines: string[] = [];
      for (let i = 0; cues && i < cues.length; i += 1) {
        lines.push(cleanCaption((cues[i] as VTTCue).text ?? ""));
      }
      next[key] = lines.filter(Boolean).join("\n");
    }
    setCaptionText((prev) =>
      prev.original === next.original && prev.dubbed === next.dubbed ? prev : next,
    );
  };

  // Start fresh when a different project is opened.
  useEffect(() => {
    setPlaying(false);
    setCurrentTime(0);
    setDuration(0);
    setActiveTrack("dubbed");
    setCaptionsEnabled(Boolean(targetVttUrl));
  }, [job.id, targetVttUrl]);

  useEffect(() => {
    const tracks: TextTrack[] = [];
    for (const el of [originalRef.current, dubbedRef.current]) {
      const track = el?.textTracks?.[0];
      if (!track) continue;
      track.mode = "hidden";
      track.addEventListener("cuechange", readCaptions);
      tracks.push(track);
    }
    readCaptions();
    return () => {
      for (const track of tracks) track.removeEventListener("cuechange", readCaptions);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job.id, targetVttUrl, sourceVttUrl]);

  // Only the chosen track is ever audible, so the two never play over each other.
  useEffect(() => {
    if (originalRef.current) originalRef.current.muted = muted || activeTrack !== "original";
    if (dubbedRef.current) dubbedRef.current.muted = muted || activeTrack !== "dubbed";
  }, [muted, activeTrack, viewMode]);

  if (!sourceUrl || !dubbedUrl) return null;

  const sourceName = languageName(job.options.source_lang, languages);
  const targetName = languageName(job.options.target_lang, languages);

  const togglePlay = async () => {
    const v1 = originalRef.current;
    const v2 = dubbedRef.current;
    if (!v1 || !v2) return;
    if (playing) {
      v1.pause();
      v2.pause();
      setPlaying(false);
      return;
    }
    const t = v2.currentTime;
    if (Math.abs(v1.currentTime - t) > 0.05) v1.currentTime = t;
    try {
      await Promise.all([v1.play(), v2.play()]);
      setPlaying(true);
    } catch {
      setPlaying(false);
    }
  };

  const handleSeek = (nextTime: number) => {
    setCurrentTime(nextTime);
    if (originalRef.current) originalRef.current.currentTime = nextTime;
    if (dubbedRef.current) dubbedRef.current.currentTime = nextTime;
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

  const total = duration || 1;
  const sideBySide = viewMode === "side-by-side";

  const frame = (track: ActiveTrack) => {
    const isOriginal = track === "original";
    const live = activeTrack === track;
    const hidden = !sideBySide && !live;
    return (
      <div
        className={`relative overflow-hidden rounded-key bg-black transition-shadow ${
          hidden ? "hidden" : "block"
        } ${live ? "shadow-[0_0_0_2px_#818cf8]" : "shadow-[0_0_0_1px_#232a3b]"}`}
      >
        <button
          type="button"
          onClick={() => setActiveTrack(track)}
          aria-pressed={live}
          title={live ? undefined : `Listen to the ${isOriginal ? "original" : "dub"}`}
          className={`absolute left-2.5 top-2.5 z-10 inline-flex items-center gap-1.5 rounded px-2 py-1 text-[12.5px] font-semibold backdrop-blur transition-colors ${
            live ? "bg-accent text-white" : "bg-black/65 text-screen-text hover:bg-black/85"
          }`}
          style={{ "--focus": "#818cf8cc" } as CSSProperties}
        >
          {live && <Volume2 size={13} aria-hidden="true" />}
          {isOriginal ? `Original, ${sourceName}` : `Dubbed, ${targetName}`}
        </button>
        {isOriginal ? (
          <video
            ref={originalRef}
            src={sourceUrl}
            crossOrigin="anonymous"
            playsInline
            preload="metadata"
            onClick={() => void togglePlay()}
            onLoadedMetadata={readCaptions}
            className="aspect-video w-full cursor-pointer bg-black object-contain"
          >
            {sourceVttUrl && (
              <track
                kind="subtitles"
                src={sourceVttUrl}
                srcLang={job.options.source_lang}
                label={`Original (${sourceName})`}
              />
            )}
          </video>
        ) : (
          <video
            ref={dubbedRef}
            src={dubbedUrl}
            crossOrigin="anonymous"
            playsInline
            preload="metadata"
            onClick={() => void togglePlay()}
            onLoadedMetadata={(e) => {
              setDuration(e.currentTarget.duration || 0);
              readCaptions();
            }}
            onTimeUpdate={handleTimeUpdate}
            onEnded={() => setPlaying(false)}
            className="aspect-video w-full cursor-pointer bg-black object-contain"
          >
            {targetVttUrl && (
              <track
                kind="subtitles"
                src={targetVttUrl}
                srcLang={job.options.target_lang}
                label={`Dubbed (${targetName})`}
              />
            )}
          </video>
        )}
        {captionsEnabled && captionText[track] && (
          <p
            className="pointer-events-none absolute inset-x-0 bottom-[6%] z-10 flex justify-center px-[6%]"
            lang={isOriginal ? job.options.source_lang : job.options.target_lang}
          >
            <span
              className={`whitespace-pre-line rounded bg-black/75 px-2.5 py-1 text-center font-medium leading-snug text-white ${
                sideBySide ? "text-[12px] sm:text-[15px]" : "text-[13px] sm:text-[19px]"
              }`}
            >
              {captionText[track]}
            </span>
          </p>
        )}
      </div>
    );
  };

  const screenKey =
    "grid h-10 w-10 shrink-0 place-items-center rounded-key text-screen-muted transition-colors hover:bg-white/10 hover:text-white";

  const subtitleFiles = (srt: string | undefined, vtt: string | undefined, stem: string) =>
    [
      srt && { href: srt, name: `${stem}.srt`, note: ".srt" },
      vtt && { href: vtt, name: `${stem}.vtt`, note: ".vtt" },
    ].filter(Boolean) as DownloadFile[];

  const downloads: { label: string; files: DownloadFile[] }[] = [
    {
      label: "Dubbed audio",
      files: dubbedAudioUrl
        ? [{ href: dubbedAudioUrl, name: `dubsync_${job.id}_dubbed_audio.wav`, note: "WAV" }]
        : [],
    },
    {
      label: "Background ambience",
      files: bgStemUrl ? [{ href: bgStemUrl, name: `dubsync_${job.id}_room_tone.wav`, note: "WAV" }] : [],
    },
    {
      label: `${targetName} subtitles`,
      files: subtitleFiles(targetSrtUrl, targetVttUrl, `dubsync_${job.id}_${job.options.target_lang}`),
    },
    {
      label: `${sourceName} subtitles`,
      files: subtitleFiles(sourceSrtUrl, sourceVttUrl, `dubsync_${job.id}_${job.options.source_lang}_source`),
    },
  ].filter((row) => row.files.length > 0);

  const stems = [
    vocalsUrl && { url: vocalsUrl, title: "Extracted vocals", note: "Before: the original speech on its own" },
    bgStemUrl && { url: bgStemUrl, title: "Background ambience", note: "Music, effects and room sound, kept" },
    dubbedAudioUrl && { url: dubbedAudioUrl, title: "Dubbed master", note: "After: the new voice over the ambience" },
  ].filter(Boolean) as { url: string; title: string; note: string }[];

  return (
    <div>
      <section
        className="rounded-card border border-line bg-screen p-3 text-screen-text sm:p-5"
        aria-label="Before and after comparison"
        style={{ "--focus": "#818cf8cc" } as CSSProperties}
      >
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3 sm:mb-4">
          <div className="flex items-center gap-3">
            <span className="hidden text-[13px] text-screen-muted sm:inline">Listening to</span>
            <div className="segmented segmented-screen" role="group" aria-label="Audio track">
              <button
                type="button"
                aria-pressed={activeTrack === "original"}
                onClick={() => setActiveTrack("original")}
              >
                Original
              </button>
              <button
                type="button"
                aria-pressed={activeTrack === "dubbed"}
                onClick={() => setActiveTrack("dubbed")}
              >
                Dubbed
              </button>
            </div>
          </div>
          <div className="segmented segmented-screen" role="group" aria-label="Layout">
            <button type="button" aria-pressed={sideBySide} onClick={() => setViewMode("side-by-side")}>
              <Columns2 size={15} aria-hidden="true" />
              Side by side
            </button>
            <button type="button" aria-pressed={!sideBySide} onClick={() => setViewMode("ab")}>
              <RectangleHorizontal size={15} aria-hidden="true" />
              A/B toggle
            </button>
          </div>
        </div>

        <div className={sideBySide ? "grid grid-cols-1 gap-3 md:grid-cols-2" : "mx-auto max-w-[860px]"}>
          {frame("original")}
          {frame("dubbed")}
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-x-1.5 gap-y-2 sm:mt-4 sm:flex-nowrap sm:gap-3">
          <button
            type="button"
            onClick={() => void togglePlay()}
            className="btn btn-primary h-11 min-h-0 w-11 shrink-0 rounded-full p-0"
            aria-label={playing ? "Pause comparison video" : "Play comparison video"}
          >
            {playing ? (
              <Pause size={18} fill="currentColor" strokeWidth={0} aria-hidden="true" />
            ) : (
              <Play size={18} fill="currentColor" strokeWidth={0} className="translate-x-px" aria-hidden="true" />
            )}
          </button>
          <button type="button" onClick={() => handleSeek(0)} className={screenKey} aria-label="Back to the start">
            <RotateCcw size={17} aria-hidden="true" />
          </button>
          <div className="order-first flex w-full min-w-0 items-center gap-2.5 px-1 sm:order-none sm:w-auto sm:flex-1 sm:gap-3 sm:px-0">
            <span className="figure w-10 text-[13px] sm:text-right">{formatClock(currentTime)}</span>
            <input
              type="range"
              className="scrub scrub-screen min-w-0 flex-1"
              aria-label="Position in video"
              min={0}
              max={total}
              step={0.05}
              value={Math.min(currentTime, total)}
              style={{ "--fill": `${(Math.min(currentTime, total) / total) * 100}%` } as CSSProperties}
              onChange={(e) => handleSeek(Number(e.target.value))}
            />
            <span className="figure w-10 text-right text-[13px] text-screen-muted sm:text-left">
              {formatClock(duration)}
            </span>
          </div>
          <span className="flex-1 sm:hidden" aria-hidden="true" />
          {targetVttUrl && (
            <button
              type="button"
              onClick={() => setCaptionsEnabled((prev) => !prev)}
              aria-pressed={captionsEnabled}
              aria-label={captionsEnabled ? "Hide subtitles" : "Show subtitles"}
              title={captionsEnabled ? "Hide subtitles" : "Show subtitles"}
              className={`${screenKey} ${captionsEnabled ? "!text-accent-bright" : ""}`}
            >
              {captionsEnabled ? (
                <Captions size={19} aria-hidden="true" />
              ) : (
                <CaptionsOff size={19} aria-hidden="true" />
              )}
            </button>
          )}
          <button
            type="button"
            onClick={() => setMuted((m) => !m)}
            aria-pressed={muted}
            aria-label={muted ? "Unmute" : "Mute"}
            className={screenKey}
          >
            {muted ? <VolumeX size={18} aria-hidden="true" /> : <Volume2 size={18} aria-hidden="true" />}
          </button>
        </div>
      </section>

      <div className="mt-8 grid grid-cols-1 gap-8 lg:grid-cols-[minmax(0,1fr)_340px] lg:gap-10">
        {stems.length > 0 && (
          <section aria-labelledby="stems-title">
            <h3 id="stems-title" className="display text-[20px]">
              Listen to the audio on its own
            </h3>
            <ul className="card mt-4 divide-y divide-line">
              {stems.map((stem) => (
                <li key={stem.title} className="grid grid-cols-1 items-center gap-x-6 gap-y-2 px-5 py-4 sm:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
                  <div>
                    <p className="text-[14.5px] font-semibold">{stem.title}</p>
                    <p className="text-[13px] text-muted">{stem.note}</p>
                  </div>
                  <AudioPlayer src={stem.url} label={stem.title.toLowerCase()} />
                </li>
              ))}
            </ul>
          </section>
        )}

        <section aria-labelledby="downloads-title">
          <h3 id="downloads-title" className="display text-[20px]">
            Download
          </h3>
          <a
            href={dubbedUrl}
            target="_blank"
            rel="noopener noreferrer"
            download={`dubsync_${job.id}_${job.options.target_lang}.mp4`}
            className="btn btn-primary btn-lg btn-wide mt-4"
          >
            <Download size={18} aria-hidden="true" />
            Dubbed video, MP4
          </a>
          {downloads.length > 0 && (
            <ul className="mt-3 divide-y divide-line border-y border-line">
              {downloads.map((row) => (
                <li key={row.label} className="flex min-h-[46px] items-center justify-between gap-3">
                  <span className="text-[14.5px] font-medium">{row.label}</span>
                  <span className="flex items-center gap-1">
                    {row.files.map((file) => (
                      <a
                        key={file.name}
                        href={file.href}
                        target="_blank"
                        rel="noopener noreferrer"
                        download={file.name}
                        aria-label={`Download ${row.label.toLowerCase()}, ${file.note.replace(".", "")}`}
                        className="inline-flex min-h-[34px] items-center gap-1.5 rounded-key px-2 text-muted transition-colors hover:bg-tint hover:text-fg"
                      >
                        <span className="figure text-[12.5px]">{file.note}</span>
                        <Download size={15} aria-hidden="true" />
                      </a>
                    ))}
                  </span>
                </li>
              ))}
            </ul>
          )}
          <p className="mt-5 text-[13.5px] text-muted">
            Something to fix?{" "}
            <button type="button" className="link" onClick={onEditScript}>
              Edit the script
            </button>{" "}
            and dub it again from there.
          </p>
        </section>
      </div>
    </div>
  );
}
