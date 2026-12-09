import { useEffect, useRef, useState } from "react";
import { Pause, Play, X } from "lucide-react";
import { formatCue } from "../../lib/format";

export type PreviewKind = "original" | "dub";

export interface PreviewRequest {
  /** Changes on every press, so pressing the same line again replays it. */
  nonce: number;
  idx: number;
  kind: PreviewKind;
  start: number;
  end: number;
}

interface LinePreviewProps {
  request: PreviewRequest;
  src: string;
  /** False when the dub exists only as sound: there is no picture to show. */
  hasPicture: boolean;
  /** Lifts the card clear of a sticky footer. */
  raised: boolean;
  onPlayingChange: (playing: boolean) => void;
  onClose: () => void;
}

/** A small player that sits in the corner and plays one script line from the clip, then stops. */
export function LinePreview({ request, src, hasPicture, raised, onPlayingChange, onClose }: LinePreviewProps) {
  const mediaRef = useRef<HTMLVideoElement | null>(null);
  const [playing, setPlaying] = useState(false);
  const [failed, setFailed] = useState(false);

  const report = (value: boolean) => {
    setPlaying(value);
    onPlayingChange(value);
  };

  // Jump to the line and play it whenever a line is pressed.
  useEffect(() => {
    const el = mediaRef.current;
    if (!el) return;
    setFailed(false);
    const go = () => {
      el.currentTime = Math.max(0, request.start);
      void el.play().catch(() => report(false));
    };
    if (el.readyState >= 1) go();
    else el.addEventListener("loadedmetadata", go, { once: true });
    return () => el.removeEventListener("loadedmetadata", go);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [request.nonce]);

  // Stop at the end of the line. Checked every frame: `timeupdate` alone overshoots by a syllable.
  useEffect(() => {
    if (!playing) return;
    let frame = 0;
    const tick = () => {
      const el = mediaRef.current;
      if (!el) return;
      if (el.currentTime >= request.end) {
        el.pause();
        return;
      }
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [playing, request.end, request.nonce]);

  const toggle = () => {
    const el = mediaRef.current;
    if (!el) return;
    if (!el.paused) {
      el.pause();
      return;
    }
    if (el.currentTime >= request.end - 0.05 || el.currentTime < request.start - 0.05) {
      el.currentTime = Math.max(0, request.start);
    }
    void el.play().catch(() => report(false));
  };

  const what = request.kind === "original" ? "Original" : "Dubbed";

  return (
    <aside
      aria-label="Line preview"
      className={`fixed inset-x-3 z-30 flex overflow-hidden rounded-card border border-line-strong bg-surface sm:inset-x-auto sm:right-6 sm:block sm:w-[208px] min-[1600px]:w-[280px] ${
        raised ? "bottom-[144px] sm:bottom-[104px]" : "bottom-4 sm:bottom-6"
      }`}
      style={{ boxShadow: "0 24px 48px -16px #000000e6" }}
    >
      {/* One element per source: switching between original and dub starts from a clean load. */}
      <video
        key={`${request.kind}:${src}`}
        ref={mediaRef}
        src={src}
        playsInline
        preload="metadata"
        onPlay={() => report(true)}
        onPause={() => report(false)}
        onEnded={() => report(false)}
        onError={() => {
          setFailed(true);
          report(false);
        }}
        onClick={toggle}
        className={
          hasPicture
            ? "aspect-video w-[104px] shrink-0 cursor-pointer self-center bg-black object-contain sm:w-full"
            : "hidden"
        }
      />
      <div className="flex min-w-0 flex-1 items-center gap-2.5 px-2.5 py-2">
        <button
          type="button"
          className="btn btn-primary h-9 min-h-0 w-9 shrink-0 rounded-full p-0"
          onClick={toggle}
          aria-label={playing ? "Pause the line" : "Play the line again"}
        >
          {playing ? (
            <Pause size={14} fill="currentColor" strokeWidth={0} aria-hidden="true" />
          ) : (
            <Play size={14} fill="currentColor" strokeWidth={0} className="translate-x-px" aria-hidden="true" />
          )}
        </button>
        <p className="min-w-0 flex-1 text-[12.5px] leading-tight">
          <span className="block truncate font-semibold">
            {failed ? "This clip could not be played" : `Line ${request.idx + 1}, ${what.toLowerCase()}`}
          </span>
          <span className="figure block truncate text-[11.5px] text-muted">
            {formatCue(request.start)}–{formatCue(request.end)}
          </span>
        </p>
        <button
          type="button"
          className="btn btn-quiet h-8 min-h-0 w-8 shrink-0 p-0"
          aria-label="Close the preview"
          onClick={onClose}
        >
          <X size={15} aria-hidden="true" />
        </button>
      </div>
    </aside>
  );
}
