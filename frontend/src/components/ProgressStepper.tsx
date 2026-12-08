import {
  CheckCircle2,
  Circle,
  Clock,
  Cpu,
  DollarSign,
  Headphones,
  Loader2,
  PauseCircle,
  RotateCcw,
  SkipForward,
  Square,
  Terminal,
  Waves,
  XCircle,
} from "lucide-react";
import { resolveArtifactUrl } from "../api";
import type { JobRecord, StageName, StageState } from "../types";

interface ProgressStepperProps {
  job: JobRecord;
  busyAction?: boolean;
  onCancel?: () => void;
  onRunFrom?: (stage: StageName) => void;
}

function StageIcon({ status }: { status: StageState["status"] }) {
  switch (status) {
    case "completed":
      return <CheckCircle2 className="h-4 w-4 text-emerald-400" />;
    case "running":
      return <Loader2 className="h-4 w-4 animate-spin text-indigo-400" />;
    case "failed":
      return <XCircle className="h-4 w-4 text-rose-400" />;
    case "skipped":
      return <SkipForward className="h-4 w-4 text-slate-400" />;
    default:
      return <Circle className="h-4 w-4 text-slate-600" />;
  }
}

function statusPillClasses(status: JobRecord["status"]): string {
  switch (status) {
    case "completed":
      return "bg-emerald-500/15 text-emerald-300";
    case "failed":
      return "bg-rose-500/15 text-rose-300";
    case "awaiting_payment":
      return "bg-emerald-500/20 text-emerald-200";
    case "awaiting_review":
      return "bg-amber-500/20 text-amber-300";
    case "cancelled":
      return "bg-slate-600/25 text-slate-300";
    case "queued":
      return "bg-sky-500/15 text-sky-300";
    default:
      return "bg-indigo-500/15 text-indigo-300";
  }
}

function formatStatusLabel(status: JobRecord["status"]): string {
  if (status === "awaiting_payment") return "Awaiting Payment";
  if (status === "awaiting_review") return "Awaiting Review";
  return status;
}

export function ProgressStepper({
  job,
  busyAction = false,
  onCancel,
  onRunFrom,
}: ProgressStepperProps) {
  const isActive = job.status === "running" || job.status === "queued";
  const vocalsUrl = resolveArtifactUrl(job, "vocals_stem.wav");
  const bgUrl = resolveArtifactUrl(job, "bg_stem.wav");
  const dubbedAudioUrl = resolveArtifactUrl(job, "dubbed_audio.wav");
  const hasAnyAudioStem = Boolean(vocalsUrl || bgUrl || dubbedAudioUrl);

  const canRerunStage = (stageName: StageName): boolean => {
    if (isActive || busyAction || !onRunFrom || job.status === "awaiting_payment") return false;
    if (stageName === "stems") return true;
    if (stageName === "director") {
      return Boolean(job.artifacts["vocals_stem.wav"]) || job.stages[0]?.status === "completed";
    }
    if (stageName === "voice") {
      return job.segments.length > 0 || job.stages[1]?.status === "completed";
    }
    if (stageName === "lipsync") {
      return Boolean(job.artifacts["dubbed_audio.wav"]) || job.stages[2]?.status === "completed";
    }
    return false;
  };

  const telemetry = job.telemetry;
  const totalEstUsd = telemetry
    ? telemetry.vertex_director_cost_usd +
      telemetry.vertex_tts_cost_usd +
      telemetry.l4_estimated_cost_usd
    : 0;

  return (
    <section className="studio-card p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-sm font-semibold text-white">
              4-Stage Dubbing Pipeline
            </h2>
            <span className="rounded bg-studio-elevated px-2 py-0.5 font-mono text-[11px] text-slate-400">
              #{job.id}
            </span>
            {telemetry?.engine_mode && (
              <span className="rounded bg-indigo-500/15 px-2 py-0.5 font-mono text-[10px] font-medium text-indigo-300">
                {telemetry.engine_mode}
              </span>
            )}
            {job.mock_mode && (
              <span className="rounded bg-amber-500/15 px-2 py-0.5 text-[10px] font-medium text-amber-300">
                MOCK
              </span>
            )}
          </div>
          <p className="text-xs text-slate-400">
            {job.filename} &middot; {job.options.source_lang.toUpperCase()} &rarr;{" "}
            {job.options.target_lang.toUpperCase()} ({job.options.accent})
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          {isActive && onCancel && (
            <button
              type="button"
              disabled={busyAction}
              onClick={onCancel}
              className="inline-flex items-center gap-1 rounded-lg border border-rose-500/40 bg-rose-500/10 px-2.5 py-1 text-xs font-medium text-rose-200 transition hover:bg-rose-500/20 disabled:opacity-40"
            >
              <Square className="h-3 w-3 fill-current" />
              Cancel
            </button>
          )}
          <span className="font-mono text-xs font-semibold text-indigo-300">
            {Math.round(job.progress)}%
          </span>
          <span
            className={`rounded-full px-2.5 py-0.5 text-xs font-medium capitalize ${statusPillClasses(job.status)}`}
          >
            {formatStatusLabel(job.status)}
          </span>
        </div>
      </div>

      {/* L4 GPU Queue Banner */}
      {job.queue_state === "queued" && job.status === "queued" && (
        <div className="flex items-center justify-between gap-3 rounded-lg border border-sky-500/35 bg-sky-500/10 px-3.5 py-2 text-xs text-sky-200">
          <div className="flex items-center gap-2">
            <Clock className="h-4 w-4 shrink-0 text-sky-400" />
            <span>
              Waiting for NVIDIA L4 Cloud Run GPU slot
              {job.queue_position ? ` (Queue Position #${job.queue_position})` : ""}. Your job will
              start automatically as soon as the active GPU finishes.
            </span>
          </div>
        </div>
      )}

      {/* Awaiting Review Banner */}
      {job.status === "awaiting_review" && (
        <div className="flex items-center gap-2 rounded-lg border border-amber-500/35 bg-amber-500/10 px-3.5 py-2 text-xs text-amber-200">
          <PauseCircle className="h-4 w-4 shrink-0 text-amber-400" />
          <span>
            Paused for your review. Audition stems below or edit the Director Plan &amp; Voice
            Casting, then run Voice Preview (0 GPU) or Voice + TBDub (L4).
          </span>
        </div>
      )}

      {/* Progress Bar */}
      <div className="h-1.5 w-full overflow-hidden rounded-full bg-studio-bg">
        <div
          className={`h-full transition-all duration-300 ${
            job.status === "failed"
              ? "bg-rose-500"
              : job.status === "completed"
                ? "bg-emerald-500"
                : job.status === "awaiting_review"
                  ? "bg-amber-400"
                  : "bg-gradient-to-r from-indigo-500 to-violet-500"
          }`}
          style={{ width: `${Math.max(4, Math.min(100, job.progress))}%` }}
        />
      </div>

      {/* 4-Stage Stepper Cards with Per-Stage Re-run Controls */}
      <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-4">
        {job.stages.map((stage, idx) => {
          const isRunning = stage.status === "running";
          const isDone = stage.status === "completed";
          const isFailed = stage.status === "failed";
          const showRerun = canRerunStage(stage.name);
          return (
            <div
              key={stage.name}
              className={`flex flex-col justify-between rounded-lg border p-3 transition ${
                isRunning
                  ? "border-indigo-500/60 bg-indigo-500/10"
                  : isDone
                    ? "border-emerald-500/30 bg-emerald-500/5"
                    : isFailed
                      ? "border-rose-500/40 bg-rose-500/10"
                      : "border-studio-border bg-studio-bg/50"
              }`}
            >
              <div>
                <div className="flex items-center justify-between gap-1">
                  <span className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
                    Stage {idx + 1}
                  </span>
                  <StageIcon status={stage.status} />
                </div>
                <p className="mt-1.5 text-xs font-semibold text-slate-100">
                  {stage.label}
                </p>
                <p className="mt-1 line-clamp-2 text-[11px] leading-snug text-slate-400">
                  {stage.message || "Waiting..."}
                </p>
              </div>

              <div className="mt-2 flex items-center justify-between gap-1 pt-1">
                <span className="font-mono text-[10px] text-slate-500">
                  {stage.duration_s != null ? `${stage.duration_s.toFixed(1)}s` : "\u00A0"}
                </span>
                {showRerun && (
                  <button
                    type="button"
                    onClick={() => onRunFrom?.(stage.name)}
                    className="inline-flex items-center gap-1 rounded border border-studio-border bg-studio-elevated px-1.5 py-0.5 text-[10px] font-medium text-slate-300 transition hover:border-indigo-500/50 hover:text-white"
                    title={`Re-run pipeline starting from Stage ${idx + 1} (${stage.label})`}
                  >
                    <RotateCcw className="h-2.5 w-2.5" />
                    Re-run
                  </button>
                )}
              </div>
            </div>
          );
        })}
      </div>

      {/* Telemetry & Ambience Leveler Readout */}
      {telemetry && (telemetry.l4_gpu_s > 0 || telemetry.ambience_leveler_applied != null || totalEstUsd > 0) && (
        <div className="flex flex-wrap items-center gap-3 rounded-lg border border-studio-border bg-studio-bg/60 px-3 py-2 text-[11px] text-slate-300">
          {telemetry.l4_gpu_s > 0 && (
            <span className="inline-flex items-center gap-1 font-mono">
              <Cpu className="h-3.5 w-3.5 text-indigo-400" />
              L4 GPU: {telemetry.l4_gpu_s.toFixed(1)}s
            </span>
          )}
          {telemetry.cold_start_s != null && (
            <span className="font-mono text-slate-400">
              Worker Boot: {telemetry.cold_start_s.toFixed(1)}s
            </span>
          )}
          {totalEstUsd > 0 && (
            <span className="inline-flex items-center gap-1 font-mono text-emerald-300">
              <DollarSign className="h-3.5 w-3.5" />
              Est. ${totalEstUsd.toFixed(4)}
            </span>
          )}
          {telemetry.ambience_leveler_applied != null && (
            <span className="inline-flex items-center gap-1 text-slate-300">
              <Waves className="h-3.5 w-3.5 text-violet-400" />
              Ambience Leveler:{" "}
              <strong className={telemetry.ambience_leveler_applied ? "text-emerald-300" : "text-slate-400"}>
                {telemetry.ambience_leveler_applied ? "Applied (2.0s)" : "Skipped (Music/Clean)"}
              </strong>
              {telemetry.music_rms_db != null && telemetry.crowd_rms_db != null && (
                <span className="font-mono text-[10px] text-slate-500">
                  (music {telemetry.music_rms_db.toFixed(1)} dB, crowd {telemetry.crowd_rms_db.toFixed(1)} dB)
                </span>
              )}
            </span>
          )}
        </div>
      )}

      {/* Inline Audio Stem Audition Players */}
      {hasAnyAudioStem && (
        <div className="rounded-lg border border-studio-border bg-studio-bg/50 p-3 space-y-2">
          <div className="flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider text-slate-400">
            <Headphones className="h-3.5 w-3.5 text-indigo-400" />
            Audition Intermediate Audio Stems
          </div>
          <div className="grid grid-cols-1 gap-2.5 md:grid-cols-3">
            {vocalsUrl && (
              <div className="rounded-md border border-studio-border/80 bg-studio-surface/70 p-2">
                <p className="mb-1 text-[11px] font-medium text-slate-200">
                  Stage 1 · Extracted Vocals
                </p>
                <audio controls preload="none" src={vocalsUrl} className="h-8 w-full" />
              </div>
            )}
            {bgUrl && (
              <div className="rounded-md border border-studio-border/80 bg-studio-surface/70 p-2">
                <p className="mb-1 text-[11px] font-medium text-slate-200">
                  Stage 1 · Background / Crowd Stem
                </p>
                <audio controls preload="none" src={bgUrl} className="h-8 w-full" />
              </div>
            )}
            {dubbedAudioUrl && (
              <div className="rounded-md border border-emerald-500/30 bg-emerald-500/5 p-2">
                <p className="mb-1 text-[11px] font-medium text-emerald-200">
                  Stage 3 · Dubbed Master (-16 LUFS)
                </p>
                <audio controls preload="none" src={dubbedAudioUrl} className="h-8 w-full" />
              </div>
            )}
          </div>
        </div>
      )}

      {job.error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
          <span className="font-semibold">Error: </span>
          {job.error}
        </div>
      )}

      {/* Live Logs */}
      {job.logs.length > 0 && (
        <div className="rounded-lg border border-studio-border bg-black/50 p-3">
          <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider text-slate-500">
            <Terminal className="h-3.5 w-3.5" />
            Live Pipeline Stream
          </div>
          <div className="max-h-36 overflow-y-auto font-mono text-[11px] leading-relaxed text-slate-300 space-y-0.5">
            {job.logs.slice(-30).map((line, i) => (
              <div key={`${i}-${line.slice(0, 14)}`} className="break-all">
                {line}
              </div>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
