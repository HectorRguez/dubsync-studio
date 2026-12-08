import { useEffect, useState } from "react";
import {
  Check,
  Mic,
  Play,
  Plus,
  Save,
  Sliders,
  Sparkles,
  Trash2,
  Video,
} from "lucide-react";
import type { FaceSlot, JobRecord, SpeechSegment, StageName } from "../types";

interface DirectorPlanEditorProps {
  job: JobRecord;
  saving: boolean;
  running: boolean;
  onSavePlan: (payload: {
    segments: SpeechSegment[];
    speaker_casting: Record<string, string>;
  }) => Promise<void>;
  onRunFrom: (startFrom: StageName, stopAfter: StageName | null) => Promise<void>;
}

export function DirectorPlanEditor({
  job,
  saving,
  running,
  onSavePlan,
  onRunFrom,
}: DirectorPlanEditorProps) {
  const [segments, setSegments] = useState<SpeechSegment[]>(job.segments);
  const [casting, setCasting] = useState<Record<string, string>>(job.speaker_casting ?? {});
  const [dirty, setDirty] = useState(false);
  const [savedFlash, setSavedFlash] = useState(false);

  useEffect(() => {
    setSegments(job.segments);
    setCasting(job.speaker_casting ?? {});
    setDirty(false);
  }, [job.id, job.updated_at]);

  if (job.segments.length === 0) return null;

  const isLocked = job.status === "running" || job.status === "queued";
  const isReview = job.status === "awaiting_review";

  const updateSeg = (idx: number, patch: Partial<SpeechSegment>) => {
    setSegments((prev) => prev.map((s, i) => (i === idx ? { ...s, ...patch } : s)));
    setDirty(true);
  };

  const removeSeg = (idx: number) => {
    setSegments((prev) =>
      prev.filter((_, i) => i !== idx).map((s, i) => ({ ...s, index: i })),
    );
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
    setDirty(true);
  };

  const handleSave = async () => {
    await onSavePlan({ segments, speaker_casting: casting });
    setDirty(false);
    setSavedFlash(true);
    setTimeout(() => setSavedFlash(false), 1800);
  };

  const handleSaveAndRun = async (startFrom: StageName, stopAfter: StageName | null) => {
    if (dirty) {
      await onSavePlan({ segments, speaker_casting: casting });
      setDirty(false);
    }
    await onRunFrom(startFrom, stopAfter);
  };

  const speakerKeys = Array.from(
    new Set([
      ...Object.keys(casting),
      ...segments.map((s) => s.speaker_id || "SPEAKER_00"),
    ]),
  );

  return (
    <section
      className={`studio-card p-5 space-y-4 ${
        isReview ? "border-amber-500/50 ring-1 ring-amber-500/30" : ""
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <Sliders className="h-4 w-4 text-indigo-400" />
            <h2 className="text-sm font-semibold text-white">
              Director Plan &amp; Voice Casting Editor
            </h2>
            {isReview && (
              <span className="rounded-full bg-amber-500/20 px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-amber-300">
                Awaiting Your Review
              </span>
            )}
            {dirty && (
              <span className="rounded bg-indigo-500/20 px-1.5 py-0.5 text-[10px] text-indigo-300">
                Unsaved edits
              </span>
            )}
          </div>
          <p className="mt-0.5 text-xs text-slate-400">
            Fine-tune timestamps, translated clauses, speaker [LEFT]/[RIGHT] slots, energy dB, and
            Vertex Voice Design prompts before rendering audio or TBDub video.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={isLocked || saving || !dirty}
            onClick={() => void handleSave()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-studio-border bg-studio-elevated px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-indigo-500/50 hover:text-white disabled:opacity-40"
          >
            {savedFlash ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Save className="h-3.5 w-3.5" />}
            {saving ? "Saving..." : savedFlash ? "Saved" : "Save Plan"}
          </button>

          <button
            type="button"
            disabled={isLocked || running}
            onClick={() => void handleSaveAndRun("voice", "voice")}
            className="inline-flex items-center gap-1.5 rounded-lg border border-violet-500/40 bg-violet-500/15 px-3 py-1.5 text-xs font-semibold text-violet-200 transition hover:bg-violet-500/25 disabled:opacity-40"
            title="Synthesizes audio via Vertex AI Gemini 3.8 TTS with 0 L4 GPU cost"
          >
            <Mic className="h-3.5 w-3.5" />
            Voice Preview (0 GPU)
          </button>

          <button
            type="button"
            disabled={isLocked || running}
            onClick={() => void handleSaveAndRun("voice", null)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-lg shadow-emerald-600/25 transition hover:bg-emerald-500 disabled:opacity-40"
          >
            <Play className="h-3.5 w-3.5" />
            {running ? "Dispatching..." : "Run Voice + TBDub (L4)"}
          </button>

          {job.artifacts["dubbed_audio.wav"] && (
            <button
              type="button"
              disabled={isLocked || running}
              onClick={() => void handleSaveAndRun("lipsync", null)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-500/40 bg-indigo-500/15 px-3 py-1.5 text-xs font-medium text-indigo-200 transition hover:bg-indigo-500/25 disabled:opacity-40"
            >
              <Video className="h-3.5 w-3.5" />
              Re-run Lip-Sync Only
            </button>
          )}
        </div>
      </div>

      {/* Per-Speaker Voice Casting Prompts */}
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        {speakerKeys.map((spk) => (
          <div
            key={spk}
            className="rounded-lg border border-studio-border bg-studio-bg/70 p-3 space-y-1.5"
          >
            <label className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-violet-300">
              <Sparkles className="h-3 w-3" />
              {spk} Voice Design Casting Prompt
            </label>
            <textarea
              rows={2}
              disabled={isLocked}
              value={casting[spk] ?? ""}
              onChange={(e) => {
                setCasting((prev) => ({ ...prev, [spk]: e.target.value }));
                setDirty(true);
              }}
              placeholder="e.g. Adult male, 30s, warm baritone, relaxed conversational pace, native Castilian speaker..."
              className="w-full resize-none rounded-md border border-studio-border bg-studio-surface px-2.5 py-1.5 text-xs text-slate-100 outline-none focus:border-indigo-500 disabled:opacity-50"
            />
          </div>
        ))}
      </div>

      {/* Interactive Clause Table */}
      <div className="rounded-lg border border-studio-border bg-studio-bg/50 overflow-hidden">
        <div className="flex items-center justify-between border-b border-studio-border px-3 py-2">
          <span className="text-xs font-medium text-slate-300">
            Pause-Aligned Clauses ({segments.length})
          </span>
          <button
            type="button"
            disabled={isLocked}
            onClick={addSeg}
            className="inline-flex items-center gap-1 rounded-md border border-studio-border bg-studio-elevated px-2 py-1 text-[11px] text-slate-300 hover:text-white disabled:opacity-40"
          >
            <Plus className="h-3 w-3" />
            Add Clause
          </button>
        </div>

        <div className="max-h-96 overflow-y-auto divide-y divide-studio-border/60">
          {segments.map((seg, idx) => (
            <div
              key={`${idx}-${seg.index}`}
              className="grid grid-cols-1 gap-2 p-3 md:grid-cols-12 md:items-start"
            >
              {/* Timing + Speaker Controls */}
              <div className="space-y-1.5 md:col-span-3">
                <div className="flex items-center gap-1">
                  <input
                    type="number"
                    step="0.05"
                    min="0"
                    disabled={isLocked}
                    value={seg.start}
                    onChange={(e) => updateSeg(idx, { start: parseFloat(e.target.value) || 0 })}
                    className="w-16 rounded border border-studio-border bg-studio-surface px-1.5 py-1 font-mono text-[11px] text-indigo-300 outline-none focus:border-indigo-500"
                    title="Start time (s)"
                  />
                  <span className="text-[10px] text-slate-500">&rarr;</span>
                  <input
                    type="number"
                    step="0.05"
                    min="0.15"
                    disabled={isLocked}
                    value={seg.end}
                    onChange={(e) => updateSeg(idx, { end: parseFloat(e.target.value) || 0.2 })}
                    className="w-16 rounded border border-studio-border bg-studio-surface px-1.5 py-1 font-mono text-[11px] text-indigo-300 outline-none focus:border-indigo-500"
                    title="End time (s)"
                  />
                </div>

                <div className="flex items-center gap-1.5">
                  <select
                    disabled={isLocked}
                    value={seg.speaker_id ?? "SPEAKER_00"}
                    onChange={(e) => updateSeg(idx, { speaker_id: e.target.value })}
                    className="rounded border border-studio-border bg-studio-surface px-1.5 py-0.5 text-[10px] text-slate-200 outline-none"
                  >
                    {speakerKeys.map((sk) => (
                      <option key={sk} value={sk}>
                        {sk}
                      </option>
                    ))}
                  </select>
                  <select
                    disabled={isLocked}
                    value={seg.speaker_slot ?? "auto"}
                    onChange={(e) => updateSeg(idx, { speaker_slot: e.target.value as FaceSlot })}
                    className="rounded border border-studio-border bg-studio-surface px-1.5 py-0.5 text-[10px] text-emerald-300 outline-none"
                    title="Face tracking slot"
                  >
                    <option value="auto">AUTO</option>
                    <option value="left">LEFT</option>
                    <option value="right">RIGHT</option>
                  </select>
                  <input
                    type="number"
                    step="0.5"
                    min="-3"
                    max="3"
                    disabled={isLocked}
                    value={seg.energy_offset_db ?? 0}
                    onChange={(e) =>
                      updateSeg(idx, { energy_offset_db: parseFloat(e.target.value) || 0 })
                    }
                    className="w-12 rounded border border-studio-border bg-studio-surface px-1 py-0.5 font-mono text-[10px] text-amber-300 outline-none"
                    title="Energy offset (dB, -3 to +3)"
                  />
                  <span className="text-[9px] text-slate-500">dB</span>
                </div>
              </div>

              {/* Source Transcript */}
              <div className="md:col-span-4">
                <textarea
                  rows={2}
                  disabled={isLocked}
                  value={seg.text}
                  onChange={(e) => updateSeg(idx, { text: e.target.value })}
                  placeholder="Source transcript..."
                  className="w-full resize-none rounded border border-studio-border/60 bg-studio-surface/60 px-2 py-1 text-xs text-slate-400 outline-none focus:border-indigo-500"
                />
              </div>

              {/* Target Dubbed Translation */}
              <div className="flex items-start gap-1.5 md:col-span-5">
                <textarea
                  rows={2}
                  disabled={isLocked}
                  value={seg.translated_text ?? ""}
                  onChange={(e) => updateSeg(idx, { translated_text: e.target.value })}
                  placeholder="Target dubbed clause..."
                  className="w-full resize-none rounded border border-indigo-500/30 bg-studio-surface px-2 py-1 text-xs text-white outline-none focus:border-indigo-500"
                />
                <button
                  type="button"
                  disabled={isLocked || segments.length <= 1}
                  onClick={() => removeSeg(idx)}
                  className="mt-1 rounded p-1 text-slate-500 hover:bg-rose-500/15 hover:text-rose-300 disabled:opacity-30"
                  title="Remove clause"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
