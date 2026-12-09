import { useEffect, useState } from "react";
import { Check, Plus, SlidersHorizontal, Trash2 } from "lucide-react";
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

interface ScriptStepProps {
  job: JobRecord;
  languages: LanguageOption[];
  saving: boolean;
  running: boolean;
  onSavePlan: (payload: {
    segments?: SpeechSegment[];
    voice_approved?: boolean;
    script_approved?: boolean;
  }) => Promise<void>;
  onRunFrom: (startFrom: StageName, stopAfter: StageName | null) => Promise<void>;
}

type RunChoice = { startFrom: StageName; stopAfter: StageName | null };

/** Step 3: the script as a two-column sheet. Read it, fix it, approve it. */
export function ScriptStep({ job, languages, saving, running, onSavePlan, onRunFrom }: ScriptStepProps) {
  const [segments, setSegments] = useState<SpeechSegment[]>(job.segments);
  const [dirty, setDirty] = useState(false);
  const [savedFlash, setSavedFlash] = useState(false);
  const [openRow, setOpenRow] = useState<number | null>(null);
  const [confirmRun, setConfirmRun] = useState<RunChoice | null>(null);

  useEffect(() => {
    setSegments(job.segments);
    setDirty(false);
    setOpenRow(null);
  }, [job.id, job.updated_at]);

  const finished = hasFinalCut(job);
  const dubbedAudioUrl = resolveArtifactUrl(job, "dubbed_audio.wav");
  const busy = saving || running;
  const sourceName = languageName(job.options.source_lang, languages);
  const targetName = languageName(job.options.target_lang, languages);

  const speakers = speakersOf(job, segments);
  const showSpeakers = speakers.length > 1;

  const updateSeg = (idx: number, patch: Partial<SpeechSegment>) => {
    setSegments((prev) => prev.map((s, i) => (i === idx ? { ...s, ...patch } : s)));
    setDirty(true);
  };

  const removeSeg = (idx: number) => {
    setSegments((prev) => prev.filter((_, i) => i !== idx).map((s, i) => ({ ...s, index: i })));
    setOpenRow(null);
    setDirty(true);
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
    setDirty(true);
  };

  const save = async () => {
    await onSavePlan({ segments });
    setDirty(false);
    setSavedFlash(true);
    window.setTimeout(() => setSavedFlash(false), 1800);
  };

  // Approving and starting are one action: save the sheet, mark both checks done, run.
  const run = async ({ startFrom, stopAfter }: RunChoice) => {
    if (dirty || !job.voice_approved || !job.script_approved) {
      await onSavePlan({ segments, voice_approved: true, script_approved: true });
      setDirty(false);
    }
    await onRunFrom(startFrom, stopAfter);
  };

  const requestRun = (choice: RunChoice) => {
    if (finished) setConfirmRun(choice);
    else void run(choice).catch(() => {});
  };

  const saveButton = (
    <button
      type="button"
      className="btn btn-secondary"
      disabled={busy || !dirty}
      onClick={() => void save().catch(() => {})}
    >
      {saving ? <Spinner /> : savedFlash ? <Check size={16} aria-hidden="true" /> : null}
      {saving ? "Saving" : savedFlash ? "Saved" : finished ? "Save changes" : "Save draft"}
    </button>
  );

  return (
    <div className="mx-auto max-w-[960px]">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 className="display text-[32px] sm:text-[38px]">Read the script</h2>
          <p className="mt-2.5 max-w-[60ch] text-muted">
            Every line that will be spoken, next to what was said. Click any line to change it.
          </p>
        </div>
        <p className="figure text-[13px] text-muted">
          {segments.length} {segments.length === 1 ? "line" : "lines"}
        </p>
      </div>

      {dubbedAudioUrl && !finished && (
        <div className="card mt-6 p-5">
          <p className="mb-3 text-[14px] font-semibold">Your audio-only mix is ready</p>
          <AudioPlayer src={dubbedAudioUrl} label="dubbed audio mix" />
        </div>
      )}

      <div className="card mt-7 overflow-hidden">
        <div className="hidden grid-cols-[104px_1fr_1fr_44px] gap-5 border-b border-line bg-paper px-6 py-2.5 text-[13px] font-semibold text-muted md:grid">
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
            return (
              <li key={idx} className={open ? "bg-paper" : undefined}>
                <div className="grid grid-cols-[1fr_44px] gap-x-3 gap-y-2.5 px-4 py-4 md:grid-cols-[104px_1fr_1fr_44px] md:gap-x-5 md:px-6">
                  <div className="col-start-1 row-start-1 flex items-center gap-3 md:block md:pt-0.5">
                    <span className="figure text-[13px] text-muted">{formatCue(seg.start)}</span>
                    {showSpeakers && (
                      <span className="flex items-center gap-1.5 text-[12.5px] font-semibold md:mt-1.5">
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
                      className="line-edit text-[14.5px] leading-relaxed text-muted focus-visible:text-ink"
                      disabled={busy}
                      value={seg.text}
                      onChange={(e) => updateSeg(idx, { text: e.target.value })}
                      placeholder="What was said"
                    />
                  </div>

                  <div className="col-span-2 min-w-0 md:col-span-1 md:col-start-3 md:row-start-1">
                    <AutoTextarea
                      aria-label={`Line ${idx + 1}, dubbed`}
                      className="line-edit font-serif text-[18px] leading-snug"
                      style={{ fontVariationSettings: '"opsz" 20' }}
                      disabled={busy}
                      value={seg.translated_text ?? ""}
                      onChange={(e) => updateSeg(idx, { translated_text: e.target.value })}
                      placeholder="What will be said"
                    />
                  </div>

                  <button
                    type="button"
                    className={`btn btn-quiet btn-icon col-start-2 row-start-1 -my-1.5 justify-self-end md:col-start-4 ${
                      open ? "!bg-tint !text-ink" : ""
                    }`}
                    aria-expanded={open}
                    aria-label={`Fine-tune line ${idx + 1}`}
                    title="Timing, speaker and delivery"
                    onClick={() => setOpenRow(open ? null : idx)}
                  >
                    <SlidersHorizontal size={16} aria-hidden="true" />
                  </button>
                </div>

                {open && (
                  <div className="flex flex-wrap items-end gap-x-4 gap-y-3 border-t border-dashed border-line-strong px-4 py-4 md:pl-[148px] md:pr-6">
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

      <div
        className={`sticky bottom-0 z-10 -mx-4 mt-8 border-t border-line bg-paper/95 px-4 py-3.5 backdrop-blur sm:mx-0 sm:px-0 sm:py-4 ${
          finished && !dirty ? "hidden" : ""
        }`}
      >
        {finished ? (
          <div className="flex items-center gap-3">
            {saveButton}
            {dirty && <span className="text-[13.5px] text-muted">Unsaved changes</span>}
          </div>
        ) : (
          <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center sm:justify-between">
            <div className="order-2 flex flex-wrap items-center gap-x-2 gap-y-2 sm:order-1">
              {saveButton}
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
              {running && <Spinner />}
              Approve script and start dubbing
            </button>
          </div>
        )}
      </div>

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
