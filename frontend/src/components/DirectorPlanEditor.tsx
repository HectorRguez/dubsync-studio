import { useEffect, useState } from "react";
import {
  Check,
  CheckCircle2,
  FileText,
  Loader2,
  Mic,
  Play,
  Plus,
  RefreshCw,
  Save,
  Sparkles,
  Trash2,
  Video,
  Volume2,
} from "lucide-react";
import { resolveArtifactUrl } from "../api";
import type { FaceSlot, JobRecord, SpeechSegment, StageName } from "../types";

interface DirectorPlanEditorProps {
  job: JobRecord;
  saving: boolean;
  running: boolean;
  regeneratingSpeaker: string | null;
  onSavePlan: (payload: {
    segments?: SpeechSegment[];
    speaker_casting?: Record<string, string>;
    voice_approved?: boolean;
    script_approved?: boolean;
  }) => Promise<void>;
  onRegenerateVoice: (payload: {
    speaker_id: string;
    casting_prompt: string;
    sample_text?: string;
  }) => Promise<void>;
  onRunFrom: (startFrom: StageName, stopAfter: StageName | null) => Promise<void>;
}

export function DirectorPlanEditor({
  job,
  saving,
  running,
  regeneratingSpeaker,
  onSavePlan,
  onRegenerateVoice,
  onRunFrom,
}: DirectorPlanEditorProps) {
  const [segments, setSegments] = useState<SpeechSegment[]>(job.segments);
  const [casting, setCasting] = useState<Record<string, string>>(job.speaker_casting ?? {});
  const [sampleTexts, setSampleTexts] = useState<Record<string, string>>({});
  const [dirty, setDirty] = useState(false);
  const [savedFlash, setSavedFlash] = useState(false);

  useEffect(() => {
    setSegments(job.segments);
    setCasting(job.speaker_casting ?? {});
    const nextSamples: Record<string, string> = {};
    for (const vp of job.voice_previews ?? []) {
      nextSamples[vp.speaker_id] = vp.sample_text;
    }
    setSampleTexts(nextSamples);
    setDirty(false);
  }, [job.id, job.updated_at]);

  if (job.segments.length === 0) return null;

  const isLocked = job.status === "running" || job.status === "queued";
  const isReview = job.status === "awaiting_review";
  const voiceApproved = Boolean(job.voice_approved);
  const scriptApproved = Boolean(job.script_approved);
  const hasAnyPreview = (job.voice_previews?.length ?? 0) > 0;
  const alreadyCompleted = Boolean(job.artifacts["final_dubbed.mp4"]);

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

  const handleApproveVoice = async () => {
    await onSavePlan({
      segments: dirty ? segments : undefined,
      speaker_casting: casting,
      voice_approved: !voiceApproved,
    });
    setDirty(false);
  };

  const handleApproveScript = async () => {
    await onSavePlan({
      segments,
      speaker_casting: dirty ? casting : undefined,
      script_approved: !scriptApproved,
    });
    setDirty(false);
  };

  const handleProcessAll = async (startFrom: StageName, stopAfter: StageName | null) => {
    if (alreadyCompleted) {
      const ok = window.confirm(
        "A finished dubbed video already exists for this job. Re-run audio mastering & lip-sync?",
      );
      if (!ok) return;
    }
    if (dirty || !voiceApproved || !scriptApproved) {
      await onSavePlan({
        segments,
        speaker_casting: casting,
        voice_approved: true,
        script_approved: true,
      });
      setDirty(false);
    }
    await onRunFrom(startFrom, stopAfter);
  };

  const speakerKeys = Array.from(
    new Set([
      ...Object.keys(casting),
      ...(job.voice_previews ?? []).map((vp) => vp.speaker_id),
      ...segments.map((s) => s.speaker_id || "SPEAKER_00"),
    ]),
  );

  const previewsBySpeaker = new Map(
    (job.voice_previews ?? []).map((vp) => [vp.speaker_id, vp]),
  );

  return (
    <section
      className={`studio-card p-5 space-y-5 ${
        isReview ? "border-amber-500/50 ring-1 ring-amber-500/30" : ""
      }`}
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <Sparkles className="h-4 w-4 text-indigo-400" />
            <h2 className="text-sm font-semibold text-white">
              Guided Dubbing Review Studio
            </h2>
            {isReview && (
              <span className="rounded-full bg-amber-500/20 px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-amber-300">
                Action Needed · Review Steps 1 &amp; 2
              </span>
            )}
            {dirty && (
              <span className="rounded bg-indigo-500/20 px-1.5 py-0.5 text-[10px] text-indigo-300">
                Unsaved edits
              </span>
            )}
          </div>
          <p className="mt-0.5 text-xs text-slate-400">
            Audition the designed voice (Step 1), verify or edit the full script (Step 2), then launch
            before/after audio mastering and TBDub lip-sync (Step 3).
          </p>
        </div>

        <button
          type="button"
          disabled={isLocked || saving || !dirty}
          onClick={() => void handleSave()}
          className="inline-flex items-center gap-1.5 rounded-lg border border-studio-border bg-studio-elevated px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-indigo-500/50 hover:text-white disabled:opacity-40"
        >
          {savedFlash ? (
            <Check className="h-3.5 w-3.5 text-emerald-400" />
          ) : (
            <Save className="h-3.5 w-3.5" />
          )}
          {saving ? "Saving..." : savedFlash ? "Saved" : "Save Draft"}
        </button>
      </div>

      {/* ==================== STEP 1: CHECK OUT THE DESIGNED / CLONED VOICE ==================== */}
      <div
        className={`rounded-xl border p-4 space-y-3 transition ${
          voiceApproved
            ? "border-emerald-500/40 bg-emerald-500/5"
            : "border-violet-500/40 bg-violet-500/5"
        }`}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span
              className={`flex h-6 w-6 items-center justify-center rounded-full text-xs font-bold ${
                voiceApproved
                  ? "bg-emerald-500/25 text-emerald-300"
                  : "bg-violet-500/25 text-violet-200"
              }`}
            >
              {voiceApproved ? <Check className="h-3.5 w-3.5" /> : "1"}
            </span>
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wide text-white">
                Step 1 &middot; Check Out the Designed Voice
              </h3>
              <p className="text-[11px] text-slate-400">
                Listen to each speaker&apos;s generated voice sample. Tweak the prompt &amp; regenerate
                instantly (0 GPU cost) until you love how it sounds.
              </p>
            </div>
          </div>

          <button
            type="button"
            disabled={isLocked || saving || (!voiceApproved && !hasAnyPreview)}
            onClick={() => void handleApproveVoice()}
            title={
              !voiceApproved && !hasAnyPreview
                ? "Generate a voice sample first so you can listen before approving"
                : undefined
            }
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              voiceApproved
                ? "border border-emerald-500/50 bg-emerald-500/20 text-emerald-200 hover:bg-emerald-500/30"
                : "bg-violet-600 text-white hover:bg-violet-500"
            } disabled:opacity-45`}
          >
            <CheckCircle2 className="h-3.5 w-3.5" />
            {voiceApproved ? "Voice Approved" : "I Like This Voice (Approve Step 1)"}
          </button>
        </div>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {speakerKeys.map((spk) => {
            const preview = previewsBySpeaker.get(spk);
            const rawUrl = preview ? resolveArtifactUrl(job, preview.artifact_name) : undefined;
            const cacheBustedUrl = rawUrl
              ? `${rawUrl}${rawUrl.includes("?") ? "&" : "?"}v=${encodeURIComponent(preview?.updated_at ?? job.updated_at)}`
              : undefined;
            const isRegen = regeneratingSpeaker === spk;
            const defaultSample =
              sampleTexts[spk] ??
              segments.find((s) => (s.speaker_id || "SPEAKER_00") === spk)?.translated_text ??
              "";

            return (
              <div
                key={spk}
                className="rounded-lg border border-studio-border bg-studio-bg/80 p-3.5 space-y-2.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5">
                    <Volume2 className="h-3.5 w-3.5 text-violet-300" />
                    <span className="text-xs font-semibold text-white">{spk}</span>
                    {preview?.speaker_slot && preview.speaker_slot !== "auto" && (
                      <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] uppercase text-emerald-300">
                        {preview.speaker_slot}
                      </span>
                    )}
                  </div>
                  <button
                    type="button"
                    disabled={isLocked || Boolean(regeneratingSpeaker)}
                    onClick={() =>
                      void onRegenerateVoice({
                        speaker_id: spk,
                        casting_prompt: casting[spk] ?? "",
                        sample_text: defaultSample,
                      })
                    }
                    className="inline-flex items-center gap-1 rounded-md border border-violet-500/40 bg-violet-500/15 px-2.5 py-1 text-[11px] font-medium text-violet-200 transition hover:bg-violet-500/25 disabled:opacity-45"
                  >
                    {isRegen ? (
                      <Loader2 className="h-3 w-3 animate-spin" />
                    ) : (
                      <RefreshCw className="h-3 w-3" />
                    )}
                    {isRegen
                      ? "Generating..."
                      : cacheBustedUrl
                        ? "Regenerate Voice"
                        : "Generate Voice Sample"}
                  </button>
                </div>

                {cacheBustedUrl ? (
                  <div className="rounded-md border border-violet-500/25 bg-studio-surface/80 p-2 space-y-1.5">
                    <audio
                      key={cacheBustedUrl}
                      controls
                      preload="metadata"
                      src={cacheBustedUrl}
                      className="h-8 w-full"
                    />
                    <p className="text-[11px] italic text-slate-400 line-clamp-2">
                      &ldquo;{preview?.sample_text}&rdquo;
                      {preview?.duration_s ? ` (${preview.duration_s.toFixed(1)}s)` : ""}
                    </p>
                  </div>
                ) : (
                  <div className="rounded-md border border-dashed border-studio-border bg-studio-surface/40 px-3 py-2 text-[11px] text-slate-400">
                    Click &ldquo;Generate Voice Sample&rdquo; to audition this speaker (~15–25s, 0 GPU cost).
                  </div>
                )}

                <div className="space-y-1">
                  <label className="block text-[10px] font-medium uppercase tracking-wider text-slate-400">
                    Voice Casting &amp; Accent Prompt
                  </label>
                  <textarea
                    rows={2}
                    disabled={isLocked}
                    value={casting[spk] ?? ""}
                    onChange={(e) => {
                      setCasting((prev) => ({ ...prev, [spk]: e.target.value }));
                      setDirty(true);
                    }}
                    placeholder="e.g. Adult male, 30s, warm baritone, natural Castilian Madrid cadence..."
                    className="w-full resize-none rounded-md border border-studio-border bg-studio-surface px-2.5 py-1.5 text-xs text-slate-100 outline-none focus:border-violet-500 disabled:opacity-50"
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* ==================== STEP 2: CHECK OUT THE FULL SCRIPT ==================== */}
      <div
        className={`rounded-xl border p-4 space-y-3 transition ${
          scriptApproved
            ? "border-emerald-500/40 bg-emerald-500/5"
            : "border-indigo-500/40 bg-studio-bg/50"
        }`}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span
              className={`flex h-6 w-6 items-center justify-center rounded-full text-xs font-bold ${
                scriptApproved
                  ? "bg-emerald-500/25 text-emerald-300"
                  : "bg-indigo-500/25 text-indigo-200"
              }`}
            >
              {scriptApproved ? <Check className="h-3.5 w-3.5" /> : "2"}
            </span>
            <div>
              <h3 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-white">
                <FileText className="h-3.5 w-3.5 text-indigo-300" />
                Step 2 &middot; Review &amp; Approve the Full Script ({segments.length} clauses)
              </h3>
              <p className="text-[11px] text-slate-400">
                Verify every translated line, timing, speaker slot, and energy offset before final synthesis.
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={isLocked}
              onClick={addSeg}
              className="inline-flex items-center gap-1 rounded-md border border-studio-border bg-studio-elevated px-2.5 py-1.5 text-[11px] text-slate-300 hover:text-white disabled:opacity-40"
            >
              <Plus className="h-3 w-3" />
              Add Line
            </button>

            <button
              type="button"
              disabled={isLocked || saving}
              onClick={() => void handleApproveScript()}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                scriptApproved
                  ? "border border-emerald-500/50 bg-emerald-500/20 text-emerald-200 hover:bg-emerald-500/30"
                  : "bg-indigo-600 text-white hover:bg-indigo-500"
              } disabled:opacity-45`}
            >
              <CheckCircle2 className="h-3.5 w-3.5" />
              {scriptApproved ? "Script Approved" : "I Agree to Full Script (Approve Step 2)"}
            </button>
          </div>
        </div>

        <div className="rounded-lg border border-studio-border bg-studio-bg/60 overflow-hidden">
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
      </div>

      {/* ==================== STEP 3: PROCESS BEFORE/AFTER AUDIO & LIP-SYNC ==================== */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-emerald-500/35 bg-gradient-to-r from-studio-bg via-studio-bg to-emerald-950/25 p-4">
        <div className="flex items-center gap-2.5">
          <span className="flex h-6 w-6 items-center justify-center rounded-full bg-emerald-500/25 text-xs font-bold text-emerald-300">
            3
          </span>
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wide text-white">
              Step 3 &middot; Process Before/After Audio &amp; Lip-Sync
            </h3>
            <p className="text-[11px] text-slate-400">
              {voiceApproved && scriptApproved
                ? "Voice & script approved! Ready to synthesize full audio mix (-16 LUFS) and render TBDub lip-sync on Cloud Run L4."
                : "Click below to approve & run full audio mastering + visual lip-sync (or preview mastered audio only first)."}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={isLocked || running}
            onClick={() => void handleProcessAll("voice", "voice")}
            className="inline-flex items-center gap-1.5 rounded-lg border border-violet-500/40 bg-violet-500/15 px-3 py-2 text-xs font-semibold text-violet-200 transition hover:bg-violet-500/25 disabled:opacity-40"
            title="Synthesizes full timeline audio mix with 0 L4 GPU cost"
          >
            <Mic className="h-3.5 w-3.5" />
            Audio Mix Only (0 GPU)
          </button>

          {job.artifacts["dubbed_audio.wav"] && (
            <button
              type="button"
              disabled={isLocked || running}
              onClick={() => void handleProcessAll("lipsync", null)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-500/40 bg-indigo-500/15 px-3 py-2 text-xs font-medium text-indigo-200 transition hover:bg-indigo-500/25 disabled:opacity-40"
            >
              <Video className="h-3.5 w-3.5" />
              Run Lip-Sync Only
            </button>
          )}

          <button
            type="button"
            disabled={isLocked || running}
            onClick={() => void handleProcessAll("voice", null)}
            className={
              alreadyCompleted
                ? "inline-flex items-center gap-2 rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-4 py-2 text-xs font-semibold text-emerald-200 transition hover:bg-emerald-500/20 disabled:opacity-40"
                : "inline-flex items-center gap-2 rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white shadow-lg shadow-emerald-600/25 transition hover:bg-emerald-500 disabled:opacity-40"
            }
          >
            {alreadyCompleted ? <RefreshCw className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            {running
              ? "Dispatching..."
              : alreadyCompleted
                ? "Re-process Audio & Lip-Sync"
                : "Process Before/After Audio & Lip-Sync"}
          </button>
        </div>
      </div>
    </section>
  );
}
