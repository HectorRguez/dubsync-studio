import { useEffect, useRef, useState, type CSSProperties } from "react";
import { Pause, Play } from "lucide-react";
import { formatClock } from "../../lib/format";

const PLAY_EVENT = "dubsync:audio-play";

interface AudioPlayerProps {
  src: string;
  /** What is being played, for screen readers: "Speaker 1 voice sample". */
  label: string;
  /** A large player is the main thing on its card; a compact one sits in a list. */
  size?: "large" | "compact";
  /** Known length, shown before the file's own metadata arrives. */
  durationHint?: number;
}

/** One play key, one scrub bar, two times. Starting one player stops any other. */
export function AudioPlayer({ src, label, size = "compact", durationHint }: AudioPlayerProps) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [playing, setPlaying] = useState(false);
  const [current, setCurrent] = useState(0);
  const [duration, setDuration] = useState(durationHint ?? 0);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    setPlaying(false);
    setCurrent(0);
    setDuration(durationHint ?? 0);
    setFailed(false);
  }, [src, durationHint]);

  useEffect(() => {
    const stopIfOther = (e: Event) => {
      const el = audioRef.current;
      if (el && (e as CustomEvent<HTMLAudioElement>).detail !== el && !el.paused) el.pause();
    };
    window.addEventListener(PLAY_EVENT, stopIfOther);
    return () => window.removeEventListener(PLAY_EVENT, stopIfOther);
  }, []);

  const toggle = async () => {
    const el = audioRef.current;
    if (!el) return;
    if (!el.paused) {
      el.pause();
      return;
    }
    window.dispatchEvent(new CustomEvent(PLAY_EVENT, { detail: el }));
    try {
      if (el.ended) el.currentTime = 0;
      await el.play();
    } catch {
      setFailed(true);
    }
  };

  const large = size === "large";
  const total = duration > 0 ? duration : 0;
  const fill = total > 0 ? Math.min(100, (current / total) * 100) : 0;

  return (
    <div className={`flex items-center ${large ? "gap-4" : "gap-3"}`}>
      <audio
        ref={audioRef}
        src={src}
        preload="metadata"
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onEnded={() => setPlaying(false)}
        onTimeUpdate={(e) => setCurrent(e.currentTarget.currentTime)}
        onLoadedMetadata={(e) => {
          const d = e.currentTarget.duration;
          if (Number.isFinite(d) && d > 0) setDuration(d);
        }}
        onError={() => setFailed(true)}
      />
      <button
        type="button"
        onClick={() => void toggle()}
        disabled={failed}
        aria-label={playing ? `Pause ${label}` : `Play ${label}`}
        className={`btn btn-primary shrink-0 rounded-full p-0 ${
          large ? "h-14 min-h-0 w-14" : "h-10 min-h-0 w-10"
        }`}
      >
        {playing ? (
          <Pause size={large ? 22 : 16} fill="currentColor" strokeWidth={0} aria-hidden="true" />
        ) : (
          <Play
            size={large ? 22 : 16}
            fill="currentColor"
            strokeWidth={0}
            className="translate-x-px"
            aria-hidden="true"
          />
        )}
      </button>
      <div className="min-w-0 flex-1">
        <input
          type="range"
          className="scrub"
          aria-label={`Position in ${label}`}
          min={0}
          max={total || 1}
          step={0.01}
          value={Math.min(current, total || 1)}
          disabled={failed || total === 0}
          style={{ "--fill": `${fill}%` } as CSSProperties}
          onChange={(e) => {
            const next = Number(e.target.value);
            setCurrent(next);
            if (audioRef.current) audioRef.current.currentTime = next;
          }}
        />
        <div className="figure -mt-0.5 flex justify-between text-[12px] text-muted">
          {failed ? (
            <span className="font-sans text-danger">This file could not be played.</span>
          ) : (
            <>
              <span>{formatClock(current)}</span>
              <span>{total > 0 ? formatClock(total) : "–:––"}</span>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
