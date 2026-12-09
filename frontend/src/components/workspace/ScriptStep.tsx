import { useCallback, useEffect, useRef, useState } from "react";
import { Check, Pause, Play, Plus, SlidersHorizontal, Trash2, Volume2 } from "lucide-react";
import { resolveArtifactUrl } from "../../api";
import {
  formatCue,
  hasFinalCut,
  languageName,
  speakerHue,
  speakerName,
  speakersOf,
} from "../../lib/format";
import type { FaceSlot, JobRecord, LanguageOption, SpeechSegment, StageName } from "../../types";
import { AudioPlayer } from "../ui/AudioPlayer";
import { ConfirmDialog } from "../ui/Dialog";
import { AutoTextarea, Spinner } from "../ui/bits";
import { LinePreview, type PreviewKind, type PreviewRequest } from "./LinePreview";

interface ScriptStepProps {
  job: JobRecord;
  languages: LanguageOption[];
  running: boolean;
  onSavePlan: (payload: {
    segments?: SpeechSegment[];
    voice_approved?: boolean;
    script_approved?: boolean;
  }) => Promise<void>;
  onRunFrom: (startFrom: StageName, stopAfter: StageName | null) => Promise<void>;
}

type RunChoice = { startFrom: StageName; stopAfter: StageName | null };
type SaveState = "clean" | "pending" | "saving" | "saved" | "error";

/** Comfortable speaking rates, in characters per second, above which a line starts to sound rushed. */
const DENSE_SCRIPTS = new Set(["ja", "zh", "ko"]);
function rushedHint(seg: SpeechSegment, targetLang: string): string | null {
  const text = (seg.translated_text ?? "").trim();
  const seconds = seg.end - seg.start;
  if (!text || seconds <= 0) return null;
  const limit = DENSE_SCRIPTS.has(targetLang.slice(0, 2).toLowerCase()) ? 9 : 21;
  if (text.length / seconds <= limit) return null;
  return `A lot to say in ${seconds.toFixed(1)} s. It may sound rushed: shorten the line or give it more time.`;
}

/** Step 3: the script as a two-column sheet. Read it, hear it, fix it, approve it. */
export function ScriptStep({ job, languages, running, onSavePlan, onRunFrom }: ScriptStepProps) {
  const [segments, setSegments] = useState<SpeechSegment[]>(job.segments);
  const [saveState, setSaveState] = useState<SaveState>("clean");
  const [starting, setStarting] = useState(false);
  const [openRow, setOpenRow] = useState<number | null>(null);
  const [confirmRun, setConfirmRun] = useState<RunChoice | null>(null);
  const [preview, setPreview] = useState<PreviewRequest | null>(null);
  const [previewPlaying, setPreviewPlaying] = useState(false);
  const [syncTick, setSyncTick] = useState(0);

  // Edits save by themselves a moment after typing stops. These refs let the save, the
  // unmount flush and the run action all see the latest sheet without re-subscribing.
  const segmentsRef = useRef(segments);
  segmentsRef.current = segments;
  const onSavePlanRef = useRef(onSavePlan);
  onSavePlanRef.current = onSavePlan;
  const versionRef = useRef(0);
  const dirtyRef = useRef(false);
  const inFlightRef = useRef<Promise<void> | null>(null);
  const timerRef = useRef<number | undefined>(undefined);

  // Signed media addresses change on every refresh. Keep the first one per file so a save
  // never reloads the clip under the preview.
  const stableUrlsRef = useRef<Record<string, string>>({});
  const stableUrl = (name: string): string | undefined => {
    const existing = stableUrlsRef.current[name];
    if (existing) return existing;
    const resolved = resolveArtifactUrl(job, name);
    if (resolved) stableUrlsRef.current[name] = resolved;
    return resolved;
  };

  // Take the server's copy whenever nothing here is waiting to be saved.
  useEffect(() => {
    if (dirtyRef.current || inFlightRef.current) return;
    setSegments(job.segments);
  }, [job.id, job.updated_at, syncTick]);

  const flush = useCallback((): Promise<void> => {
    window.clearTimeout(timerRef.current);
    if (inFlightRef.current) {
      return inFlightRef.current.then(() => (dirtyRef.current ? flush() : undefined));
    }
    if (!dirtyRef.current) return Promise.resolve();
    const version = versionRef.current;
    setSaveState("saving");
    const saving = onSavePlanRef
      .current({ segments: segmentsRef.current })
      .then(() => {
        inFlightRef.current = null;
        if (versionRef.current === version) {
          dirtyRef.current = false;
          setSaveState("saved");
          setSyncTick((t) => t + 1);
        }
      })
      .catch((err) => {
        inFlightRef.current = null;
        setSaveState("error");
        throw err;
      });
    inFlightRef.current = saving;
    return saving;
  }, []);

  const touch = () => {
    versionRef.current += 1;
    dirtyRef.current = true;
    setSaveState("pending");
    window.clearTimeout(timerRef.current);
    timerRef.current = window.setTimeout(() => void flush().catch(() => {}), 900);
  };

  // Leaving the step with something unsaved sends it on the way out.
  useEffect(
    () => () => {
      window.clearTimeout(timerRef.current);
      if (dirtyRef.current && !inFlightRef.current) {
        void onSavePlanRef.current({ segments: segmentsRef.current }).catch(() => {});
      }
    },
    [],
  );

  // Closing the tab is the one exit that cannot wait for a save.
  const unsaved = saveState === "pending" || saveState === "saving" || saveState === "error";
  useEffect(() => {
    if (!unsaved) return;
    const warn = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = "";
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [unsaved]);

  const finished = hasFinalCut(job);
  const sourceUrl = stableUrl("source.mp4");
  const finalUrl = stableUrl("final_dubbed.mp4");
  const dubbedAudioUrl = resolveArtifactUrl(job, "dubbed_audio.wav");
  const dubUrl = finalUrl ?? stableUrl("dubbed_audio.wav");
  const busy = running || starting;
  const sourceName = languageName(job.options.source_lang, languages);
  const targetName = languageName(job.options.target_lang, languages);

  const speakers = speakersOf(job, segments);
  const showSpeakers = speakers.length > 1;

  const updateSeg = (idx: number, patch: Partial<SpeechSegment>) => {
    setSegments((prev) => prev.map((s, i) => (i === idx ? { ...s, ...patch } : s)));
    touch();
  };

  const removeSeg = (idx: number) => {
    setSegments((prev) => prev.filter((_, i) => i !== idx).map((s, i) => ({ ...s, index: i })));
    setOpenRow(null);
    setPreview(null);
    touch();
  };

  const addSeg = () => {
    const last = segments[segments.length - 1];
    const start = last ? Number((last.end + 0.15).toFixed(2)) : 0.1;
    const end = Number((start + 2.0).toFixed(2));
    setSegments((prev) => [
      ...prev,
      {
        index: prev.length,
        start,
        end,
        text: "",
        translated_text: "",
        speaker_id: last?.speaker_id ?? "SPEAKER_00",
        speaker_slot: last?.speaker_slot ?? "auto",
        energy_offset_db: 0,
      },
    ]);
    setOpenRow(segments.length);
    touch();
  };

  // Approving and starting are one action: save the sheet, mark both checks done, run.
  const run = async ({ startFrom, stopAfter }: RunChoice) => {
    setStarting(true);
    try {
      window.clearTimeout(timerRef.current);
      await inFlightRef.current?.catch(() => {});
      if (dirtyRef.current || !job.voice_approved || !job.script_approved) {
        const version = versionRef.current;
        await onSavePlan({ segments: segmentsRef.current, voice_approved: true, script_approved: true });
        if (versionRef.current === version) {
          dirtyRef.current = false;
          setSaveState("saved");
        }
      }
      await onRunFrom(startFrom, stopAfter);
    } finally {
      setStarting(false);
    }
  };

  const requestRun = (choice: RunChoice) => {
    if (finished) setConfirmRun(choice);
    else void run(choice).catch(() => {});
  };

  const playLine = (idx: number, kind: PreviewKind) => {
    const seg = segments[idx];
    if (!seg) return;
    setPreview((prev) => ({
      nonce: (prev?.nonce ?? 0) + 1,
      idx,
      kind,
      start: seg.start,
      end: Math.max(seg.end, seg.start + 0.15),
    }));
  };
  const isPlaying = (idx: number, kind: PreviewKind) =>
    previewPlaying && preview?.idx === idx && preview.kind === kind;

  const rowGrid = dubUrl
    ? "grid grid-cols-[1fr_auto] gap-x-3 gap-y-2.5 px-4 py-4 md:grid-cols-[112px_1fr_1fr_88px] md:gap-x-5 md:px-6"
    : "grid grid-cols-[1fr_auto] gap-x-3 gap-y-2.5 px-4 py-4 md:grid-cols-[112px_1fr_1fr_44px] md:gap-x-5 md:px-6";
  const headGrid = dubUrl
    ? "hidden grid-cols-[112px_1fr_1fr_88px] gap-5 border-b border-line bg-canvas px-6 py-2.5 text-[13px] font-semibold text-muted md:grid"
    : "hidden grid-cols-[112px_1fr_1fr_44px] gap-5 border-b border-line bg-canvas px-6 py-2.5 text-[13px] font-semibold text-muted md:grid";

  return (
    <div className="mx-auto max-w-[960px]">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 className="display text-[26px] sm:text-[32px]">Read the script</h2>
          <p className="mt-2.5 max-w-[62ch] text-muted">
            Every line that will be spoken, next to what was said.{" "}
            {sourceUrl ? "Press a time to hear that line in the clip. " : ""}
            Click any line to change it; changes save as you type.
          </p>
        </div>
        <p className="flex items-center gap-3 text-[13px] text-muted" aria-live="polite">
          {saveState === "error" ? (
            <span className="inline-flex items-center gap-2 font-semibold text-danger">
              Not saved
              <button type="button" className="link" onClick={() => void flush().catch(() => {})}>
                Try again
              </button>
            </span>
          ) : saveState === "pending" || saveState === "saving" ? (
            <span className="inline-flex items-center gap-1.5">
              <Spinner size={13} /> Saving
            </span>
          ) : saveState === "saved" ? (
            <span className="inline-flex items-center gap-1.5 text-good">
              <Check size={14} strokeWidth={2.6} aria-hidden="true" /> Saved
            </span>
          ) : null}
          <span className="figure">
            {segments.length} {segments.length === 1 ? "line" : "lines"}
          </span>
        </p>
      </div>

      {dubbedAudioUrl && !finished && (
        <div className="card mt-6 p-5">
          <p className="mb-3 text-[14px] font-semibold">Your audio-only mix is ready</p>
          <AudioPlayer src={dubbedAudioUrl} label="dubbed audio mix" />
        </div>
      )}

      <div className="card mt-7 overflow-hidden">
        <div className={headGrid}>
          <span>Time</span>
          <span>Original, {sourceName}</span>
          <span>
            <span className="mark">Dubbed, {targetName}</span>
          </span>
          <span />
        </div>

        <ol className="divide-y divide-line">
          {segments.map((seg, idx) => {
            const spk = seg.speaker_id || "SPEAKER_00";
            const open = openRow === idx;
            const offset = seg.energy_offset_db ?? 0;
            const playingOriginal = isPlaying(idx, "original");
            const playingDub = isPlaying(idx, "dub");
            const rushed = rushedHint(seg, job.options.target_lang);
            const silent = !(seg.translated_text ?? "").trim();
            return (
              <li
                key={idx}
                className={`${open ? "bg-canvas" : ""} ${
                  playingOriginal || playingDub ? "shadow-[inset_3px_0_0_#818cf8]" : ""
                }`}
              >
                <div className={rowGrid}>
                  <div className="col-start-1 row-start-1 flex items-center gap-3 md:block">
                    {sourceUrl ? (
                      <button
                        type="button"
                        className="group -ml-1.5 inline-flex items-center gap-2 rounded-full py-0.5 pl-0.5 pr-2.5 transition-colors hover:bg-tint"
                        aria-label={`${playingOriginal ? "Pause" : "Play"} line ${idx + 1} in the original`}
                        title="Hear this line in the original clip"
                        onClick={() => playLine(idx, "original")}
                      >
                        <span
                          className={`grid h-7 w-7 shrink-0 place-items-center rounded-full transition-colors ${
                            playingOriginal
                              ? "bg-accent text-white"
                              : "bg-well text-fg group-hover:bg-accent group-hover:text-white"
                          }`}
                        >
                          {playingOriginal ? (
                            <Pause size={11} fill="currentColor" strokeWidth={0} aria-hidden="true" />
                          ) : (
                            <Play size={11} fill="currentColor" strokeWidth={0} className="translate-x-px" aria-hidden="true" />
                          )}
                        </span>
                        <span className="figure text-[13px] text-muted group-hover:text-fg">
                          {formatCue(seg.start)}
                        </span>
                      </button>
                    ) : (
                      <span className="figure text-[13px] text-muted">{formatCue(seg.start)}</span>
                    )}
                    {showSpeakers && (
                      <span className="flex items-center gap-1.5 text-[12.5px] font-semibold md:mt-2">
                        <span
                          className="h-2 w-2 shrink-0 rounded-full"
                          style={{ background: speakerHue(speakers.indexOf(spk)) }}
                        />
                        {speakerName(spk)}
                      </span>
                    )}
                  </div>

                  <div className="col-span-2 min-w-0 md:col-span-1 md:col-start-2 md:row-start-1">
                    <AutoTextarea
                      aria-label={`Line ${idx + 1}, original`}
                      className="line-edit text-[14.5px] leading-relaxed text-muted focus-visible:text-fg"
                      disabled={busy}
                      value={seg.text}
                      onChange={(e) => updateSeg(idx, { text: e.target.value })}
                      placeholder="What was said"
                    />
                  </div>

                  <div className="col-span-2 min-w-0 md:col-span-1 md:col-start-3 md:row-start-1">
                    <AutoTextarea
                      aria-label={`Line ${idx + 1}, dubbed`}
                      className="line-edit text-[16px] font-medium leading-snug text-fg"
                      disabled={busy}
                      value={seg.translated_text ?? ""}
                      onChange={(e) => updateSeg(idx, { translated_text: e.target.value })}
                      placeholder="What will be said"
                    />
                    {(rushed || silent) && (
                      <p className="mt-2 text-[12.5px] leading-snug text-warn">
                        {silent ? "No dubbed line yet. Nothing will be spoken here." : rushed}
                      </p>
                    )}
                  </div>

                  <div className="col-start-2 row-start-1 -my-1.5 flex items-start justify-self-end md:col-start-4">
                    {dubUrl && (
                      <button
                        type="button"
                        className={`btn btn-quiet btn-icon ${playingDub ? "!bg-accent !text-white" : ""}`}
                        aria-label={`${playingDub ? "Pause" : "Play"} line ${idx + 1} in the dub`}
                        title={finished ? "Hear this line in the dubbed video" : "Hear this line in the audio mix"}
                        onClick={() => playLine(idx, "dub")}
                      >
                        {playingDub ? (
                          <Pause size={15} fill="currentColor" strokeWidth={0} aria-hidden="true" />
                        ) : (
                          <Volume2 size={16} aria-hidden="true" />
                        )}
                      </button>
                    )}
                    <button
                      type="button"
                      className={`btn btn-quiet btn-icon ${open ? "!bg-tint !text-fg" : ""}`}
                      aria-expanded={open}
                      aria-label={`Fine-tune line ${idx + 1}`}
                      title="Timing, speaker and delivery"
                      onClick={() => setOpenRow(open ? null : idx)}
                    >
                      <SlidersHorizontal size={16} aria-hidden="true" />
                    </button>
                  </div>
                </div>

                {open && (
                  <div className="flex flex-wrap items-end gap-x-4 gap-y-3 border-t border-dashed border-line-strong px-4 py-4 md:pl-[156px] md:pr-6">
                    <div className="w-[92px]">
                      <label htmlFor={`seg-start-${idx}`} className="field-label">
                        Starts at
                      </label>
                      <div className="relative">
                        <input
                          id={`seg-start-${idx}`}
                          type="number"
                          step="0.05"
                          min="0"
                          className="input figure pr-7"
                          disabled={busy}
                          value={seg.start}
                          onChange={(e) => updateSeg(idx, { start: parseFloat(e.target.value) || 0 })}
                        />
                        <span className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 text-[13px] text-muted">
                          s
                        </span>
                      </div>
                    </div>
                    <div className="w-[92px]">
                      <label htmlFor={`seg-end-${idx}`} className="field-label">
                        Ends at
                      </label>
                      <div className="relative">
                        <input
                          id={`seg-end-${idx}`}
                          type="number"
                          step="0.05"
                          min="0.15"
                          className="input figure pr-7"
                          disabled={busy}
                          value={seg.end}
                          onChange={(e) => updateSeg(idx, { end: parseFloat(e.target.value) || 0.2 })}
                        />
                        <span className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 text-[13px] text-muted">
                          s
                        </span>
                      </div>
                    </div>
                    <div className="w-[150px]">
                      <label htmlFor={`seg-speaker-${idx}`} className="field-label">
                        Speaker
                      </label>
                      <select
                        id={`seg-speaker-${idx}`}
                        className="select"
                        disabled={busy}
                        value={spk}
                        onChange={(e) => updateSeg(idx, { speaker_id: e.target.value })}
                      >
                        {speakers.map((sk) => (
                          <option key={sk} value={sk}>
                            {speakerName(sk)}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="w-[170px]">
                      <label htmlFor={`seg-slot-${idx}`} className="field-label">
                        Face on screen
                      </label>
                      <select
                        id={`seg-slot-${idx}`}
                        className="select"
                        disabled={busy}
                        value={seg.speaker_slot ?? "auto"}
                        onChange={(e) => updateSeg(idx, { speaker_slot: e.target.value as FaceSlot })}
                      >
                        <option value="auto">Find automatically</option>
                        <option value="left">Left of frame</option>
                        <option value="right">Right of frame</option>
                      </select>
                    </div>
                    <div className="w-[190px]">
                      <label htmlFor={`seg-energy-${idx}`} className="field-label flex justify-between">
                        Delivery
                        <span className="figure font-normal text-muted">
                          {offset > 0 ? "+" : ""}
                          {offset.toFixed(1)} dB
                        </span>
                      </label>
                      <div className="flex h-[44px] items-center gap-2 text-[12.5px] text-muted">
                        Softer
                        <input
                          id={`seg-energy-${idx}`}
                          type="range"
                          className="scrub"
                          min={-3}
                          max={3}
                          step={0.5}
                          disabled={busy}
                          value={offset}
                          style={{ ["--fill" as string]: `${((offset + 3) / 6) * 100}%` }}
                          onChange={(e) => updateSeg(idx, { energy_offset_db: parseFloat(e.target.value) || 0 })}
                        />
                        Louder
                      </div>
                    </div>
                    <button
                      type="button"
                      className="btn btn-danger-quiet btn-sm mb-1 ml-auto"
                      disabled={busy || segments.length <= 1}
                      onClick={() => removeSeg(idx)}
                    >
                      <Trash2 size={15} aria-hidden="true" />
                      Delete line
                    </button>
                  </div>
                )}
              </li>
            );
          })}
        </ol>

        <div className="border-t border-line px-4 py-3 md:px-6">
          <button type="button" className="btn btn-quiet btn-sm -ml-2" disabled={busy} onClick={addSeg}>
            <Plus size={16} aria-hidden="true" />
            Add a line
          </button>
        </div>
      </div>

      {!finished && (
        <div className="sticky bottom-0 z-10 -mx-4 mt-8 border-t border-line bg-canvas/95 px-4 py-3.5 backdrop-blur sm:mx-0 sm:px-0 sm:py-4">
          <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center sm:justify-between">
            <div className="order-2 flex flex-wrap items-center gap-x-2 gap-y-2 sm:order-1">
              <button
                type="button"
                className="btn btn-quiet"
                disabled={busy}
                title="Hear the complete dubbed audio before the lip-sync is rendered"
                onClick={() => requestRun({ startFrom: "voice", stopAfter: "voice" })}
              >
                Audio only first
              </button>
              {dubbedAudioUrl && (
                <button
                  type="button"
                  className="btn btn-quiet"
                  disabled={busy}
                  onClick={() => requestRun({ startFrom: "lipsync", stopAfter: null })}
                >
                  Lip-sync this audio
                </button>
              )}
            </div>
            <button
              type="button"
              className="btn btn-primary btn-lg order-1 sm:order-2"
              disabled={busy}
              onClick={() => requestRun({ startFrom: "voice", stopAfter: null })}
            >
              {busy && <Spinner />}
              Approve script and start dubbing
            </button>
          </div>
        </div>
      )}

      {finished && (
        <section className="mt-6 flex flex-col gap-4 rounded-card border border-line p-5 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h3 className="text-[14.5px] font-semibold">Make a new version</h3>
            <p className="mt-0.5 text-[13.5px] text-muted">
              Dubbing again replaces the finished video with one made from this script.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={busy}
              onClick={() => requestRun({ startFrom: "voice", stopAfter: null })}
            >
              Dub again
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={busy}
              onClick={() => requestRun({ startFrom: "lipsync", stopAfter: null })}
            >
              Redo lip-sync only
            </button>
          </div>
        </section>
      )}

      {preview && (preview.kind === "original" ? sourceUrl : dubUrl) && (
        <LinePreview
          request={preview}
          src={(preview.kind === "original" ? sourceUrl : dubUrl) as string}
          hasPicture={preview.kind === "original" || Boolean(finalUrl)}
          raised={!finished}
          onPlayingChange={setPreviewPlaying}
          onClose={() => {
            setPreview(null);
            setPreviewPlaying(false);
          }}
        />
      )}

      <ConfirmDialog
        open={Boolean(confirmRun)}
        title={confirmRun?.startFrom === "lipsync" ? "Redo the lip-sync?" : "Dub this video again?"}
        body={
          confirmRun?.startFrom === "lipsync"
            ? "The finished video is rendered again from the current dubbed audio. The version you have now is replaced."
            : "The audio is recorded again from this script and the lip-sync is rendered again. The version you have now is replaced."
        }
        confirmLabel={confirmRun?.startFrom === "lipsync" ? "Redo lip-sync" : "Dub again"}
        cancelLabel="Keep this version"
        busy={busy}
        onClose={() => setConfirmRun(null)}
        onConfirm={() => {
          const choice = confirmRun;
          setConfirmRun(null);
          if (choice) void run(choice).catch(() => {});
        }}
      />
    </div>
  );
}
