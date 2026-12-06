import { CheckCircle2, Circle, Loader2, SkipForward, Terminal, XCircle } from "lucide-react";
import type { JobRecord, StageState } from "../types";

interface ProgressStepperProps {
  job: JobRecord;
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

export function ProgressStepper({ job }: ProgressStepperProps) {
  return (
    <section className="studio-card p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-sm font-semibold text-white">
              5-Stage Dubbing Pipeline
            </h2>
            <span className="rounded bg-studio-elevated px-2 py-0.5 font-mono text-[11px] text-slate-400">
              #{job.id}
            </span>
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

        <div className="flex items-center gap-3">
          <span className="font-mono text-xs font-semibold text-indigo-300">
            {Math.round(job.progress)}%
          </span>
          <span
            className={`rounded-full px-2.5 py-0.5 text-xs font-medium capitalize ${
              job.status === "completed"
                ? "bg-emerald-500/15 text-emerald-300"
                : job.status === "failed"
                  ? "bg-rose-500/15 text-rose-300"
                  : "bg-indigo-500/15 text-indigo-300"
            }`}
          >
            {job.status}
          </span>
        </div>
      </div>

      {/* Progress Bar */}
      <div className="h-1.5 w-full overflow-hidden rounded-full bg-studio-bg">
        <div
          className={`h-full transition-all duration-300 ${
            job.status === "failed"
              ? "bg-rose-500"
              : job.status === "completed"
                ? "bg-emerald-500"
                : "bg-gradient-to-r from-indigo-500 to-violet-500"
          }`}
          style={{ width: `${Math.max(4, Math.min(100, job.progress))}%` }}
        />
      </div>

      {/* 5-Stage Stepper Cards */}
      <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-5">
        {job.stages.map((stage, idx) => {
          const isRunning = stage.status === "running";
          const isDone = stage.status === "completed";
          const isFailed = stage.status === "failed";
          return (
            <div
              key={stage.name}
              className={`rounded-lg border p-3 transition ${
                isRunning
                  ? "border-indigo-500/60 bg-indigo-500/10"
                  : isDone
                    ? "border-emerald-500/30 bg-emerald-500/5"
                    : isFailed
                      ? "border-rose-500/40 bg-rose-500/10"
                      : "border-studio-border bg-studio-bg/50"
              }`}
            >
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
              {stage.duration_s != null && (
                <p className="mt-1.5 font-mono text-[10px] text-slate-500">
                  {stage.duration_s.toFixed(1)}s
                </p>
              )}
            </div>
          );
        })}
      </div>

      {job.error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
          <span className="font-semibold">Error: </span>
          {job.error}
        </div>
      )}

      {/* Pause-Aligned Clauses Table */}
      {job.segments.length > 0 && (
        <div className="rounded-lg border border-studio-border bg-studio-bg/60">
          <div className="border-b border-studio-border px-3 py-2 text-xs font-medium text-slate-300">
            Pause-Aligned Clauses ({job.segments.length})
          </div>
          <div className="max-h-40 overflow-y-auto divide-y divide-studio-border/60">
            {job.segments.map((seg) => (
              <div
                key={seg.index}
                className="grid grid-cols-1 gap-1 px-3 py-2 text-xs md:grid-cols-12 md:items-center md:gap-3"
              >
                <span className="font-mono text-[11px] text-indigo-300 md:col-span-2">
                  {seg.start.toFixed(2)}s &ndash; {seg.end.toFixed(2)}s
                  {seg.speaker_slot && seg.speaker_slot !== "auto" && (
                    <span className="ml-1.5 rounded bg-emerald-500/15 px-1 py-0.5 text-[9px] font-semibold uppercase text-emerald-300">
                      {seg.speaker_slot}
                    </span>
                  )}
                </span>
                <span className="text-slate-400 md:col-span-5">{seg.text}</span>
                <span className="text-slate-100 md:col-span-5">
                  {seg.translated_text ?? "…"}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Live Logs */}
      {job.logs.length > 0 && (
        <div className="rounded-lg border border-studio-border bg-black/50 p-3">
          <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider text-slate-500">
            <Terminal className="h-3.5 w-3.5" />
            Live Pipeline Stream
          </div>
          <div className="max-h-32 overflow-y-auto font-mono text-[11px] leading-relaxed text-slate-300 space-y-0.5">
            {job.logs.slice(-25).map((line, i) => (
              <div key={`${i}-${line.slice(0, 12)}`} className="break-all">
                {line}
              </div>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
