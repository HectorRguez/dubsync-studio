import {
  Ban,
  CheckCircle2,
  Clock,
  CreditCard,
  Loader2,
  PauseCircle,
  Trash2,
  XCircle,
} from "lucide-react";
import type { JobRecord } from "../types";

interface JobHistoryPanelProps {
  jobs: JobRecord[];
  activeJobId: string | null;
  onSelect: (job: JobRecord) => void;
  onDelete: (jobId: string) => void;
}

function StatusBadge({ status }: { status: JobRecord["status"] }) {
  switch (status) {
    case "completed":
      return <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />;
    case "failed":
      return <XCircle className="h-3.5 w-3.5 shrink-0 text-rose-400" />;
    case "awaiting_payment":
      return <CreditCard className="h-3.5 w-3.5 shrink-0 text-emerald-300" />;
    case "awaiting_review":
      return <PauseCircle className="h-3.5 w-3.5 shrink-0 text-amber-400" />;
    case "cancelled":
      return <Ban className="h-3.5 w-3.5 shrink-0 text-slate-400" />;
    case "queued":
      return <Clock className="h-3.5 w-3.5 shrink-0 text-sky-400" />;
    default:
      return <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-indigo-400" />;
  }
}

export function JobHistoryPanel({
  jobs,
  activeJobId,
  onSelect,
  onDelete,
}: JobHistoryPanelProps) {
  return (
    <aside className="studio-card flex flex-col p-4">
      <div className="mb-3 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Clock className="h-4 w-4 text-indigo-400" />
          <h2 className="text-sm font-semibold text-white">Job History</h2>
        </div>
        <span className="rounded-full bg-studio-elevated px-2 py-0.5 font-mono text-[11px] text-slate-400">
          {jobs.length}
        </span>
      </div>

      {jobs.length === 0 ? (
        <div className="rounded-lg border border-dashed border-studio-border bg-studio-bg/50 px-4 py-8 text-center text-xs text-slate-500">
          No dubbing jobs yet. Upload a video clip to begin.
        </div>
      ) : (
        <div className="space-y-2 max-h-[680px] overflow-y-auto pr-0.5">
          {jobs.map((job) => {
            const isSelected = job.id === activeJobId;
            return (
              <div
                key={job.id}
                onClick={() => onSelect(job)}
                className={`group flex cursor-pointer items-start justify-between gap-2 rounded-lg border p-3 transition ${
                  isSelected
                    ? "border-indigo-500/60 bg-indigo-500/10"
                    : "border-studio-border bg-studio-bg/60 hover:border-slate-600 hover:bg-studio-elevated/40"
                }`}
              >
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-1.5">
                    <StatusBadge status={job.status} />
                    <p className="truncate text-xs font-semibold text-slate-100">
                      {job.filename}
                    </p>
                  </div>
                  <p className="mt-1 truncate text-[11px] text-slate-400">
                    {job.options.source_lang.toUpperCase()} &rarr;{" "}
                    {job.options.target_lang.toUpperCase()} &middot; {job.options.accent}
                  </p>
                  <div className="mt-1.5 flex flex-wrap items-center gap-1.5 font-mono text-[10px] text-slate-500">
                    <span>#{job.id}</span>
                    <span>&middot;</span>
                    <span>{Math.round(job.progress)}%</span>
                    {job.status === "awaiting_payment" && (
                      <span className="rounded bg-emerald-500/20 px-1 text-emerald-300">
                        PAY
                      </span>
                    )}
                    {job.status === "awaiting_review" && (
                      <span className="rounded bg-amber-500/20 px-1 text-amber-300">
                        REVIEW
                      </span>
                    )}
                    {job.queue_state === "queued" && job.queue_position && (
                      <span className="rounded bg-sky-500/20 px-1 text-sky-300">
                        Q#{job.queue_position}
                      </span>
                    )}
                    {job.mock_mode && (
                      <span className="rounded bg-amber-500/15 px-1 text-amber-300">
                        MOCK
                      </span>
                    )}
                  </div>
                </div>

                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    onDelete(job.id);
                  }}
                  className="rounded-md p-1 text-slate-500 opacity-60 transition hover:bg-rose-500/15 hover:text-rose-300 group-hover:opacity-100"
                  title="Delete job and artifacts"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            );
          })}
        </div>
      )}
    </aside>
  );
}
