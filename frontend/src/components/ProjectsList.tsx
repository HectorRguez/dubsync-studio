import { useState } from "react";
import { ChevronRight, Plus, Trash2 } from "lucide-react";
import { formatEur } from "../api";
import { formatClock, formatWhen, languageName, projectStatus, type StatusTone } from "../lib/format";
import type { JobRecord, LanguageOption } from "../types";
import { ConfirmDialog } from "./ui/Dialog";
import { Spinner } from "./ui/bits";

interface ProjectsListProps {
  jobs: JobRecord[];
  loading: boolean;
  languages: LanguageOption[];
  onOpen: (job: JobRecord) => void;
  onNew: () => void;
  onDelete: (jobId: string) => void;
}

const CHIP: Record<StatusTone, string> = {
  turn: "chip chip-turn",
  working: "chip",
  good: "chip chip-good",
  danger: "chip chip-danger",
  idle: "chip text-muted",
};

export function StatusChip({ job }: { job: JobRecord }) {
  const { label, tone } = projectStatus(job);
  return (
    <span className={CHIP[tone]}>
      {tone === "working" && (
        <span
          className="h-1.5 w-1.5 rounded-full bg-accent-bright"
          style={{ animation: "pulse-dot 1.4s ease-in-out infinite" }}
        />
      )}
      {label}
      {job.status === "running" && <span className="figure font-normal">{Math.round(job.progress)}%</span>}
      {job.status === "queued" && job.queue_position ? (
        <span className="figure font-normal">no. {job.queue_position}</span>
      ) : null}
    </span>
  );
}

export function ProjectsList({ jobs, loading, languages, onOpen, onNew, onDelete }: ProjectsListProps) {
  const [deleting, setDeleting] = useState<JobRecord | null>(null);

  return (
    <div className="mx-auto max-w-[880px]">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <h1 className="display text-[32px] sm:text-[44px]">Projects</h1>
        {jobs.length > 0 && (
          <button type="button" className="btn btn-primary" onClick={onNew}>
            <Plus size={17} aria-hidden="true" />
            New dubbing
          </button>
        )}
      </div>

      {loading && jobs.length === 0 ? (
        <p className="mt-12 flex items-center gap-2.5 text-muted">
          <Spinner /> Loading your projects
        </p>
      ) : jobs.length === 0 ? (
        <div className="card mt-8 flex flex-col items-center px-6 py-16 text-center">
          <p className="display text-[22px]">Nothing dubbed yet</p>
          <p className="mt-2 max-w-[40ch] text-muted">
            Upload a clip, pick a language, and your first project will appear here.
          </p>
          <button type="button" className="btn btn-primary mt-7" onClick={onNew}>
            <Plus size={17} aria-hidden="true" />
            Dub a video
          </button>
        </div>
      ) : (
        <ul className="card mt-8 divide-y divide-line overflow-hidden">
          {jobs.map((job) => (
            <li key={job.id} className="group relative flex items-center transition-colors hover:bg-canvas">
              <button
                type="button"
                onClick={() => onOpen(job)}
                className="flex min-w-0 flex-1 items-center gap-4 py-4 pl-5 pr-2 text-left sm:pl-6"
              >
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-[16px] font-semibold">{job.filename}</span>
                  <span className="mt-0.5 block truncate text-[13.5px] text-muted">
                    {languageName(job.options.source_lang, languages)} to{" "}
                    {languageName(job.options.target_lang, languages)}, {job.options.accent}
                  </span>
                  <span className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1.5 sm:hidden">
                    <StatusChip job={job} />
                    <span className="text-[12.5px] text-muted">{formatWhen(job.created_at)}</span>
                  </span>
                </span>
                <span className="hidden shrink-0 sm:block">
                  <StatusChip job={job} />
                </span>
                <span className="hidden w-[132px] shrink-0 text-right text-[13px] text-muted md:block">
                  <span className="block">{formatWhen(job.created_at)}</span>
                  <span className="figure block text-[12.5px]">
                    {job.duration_s ? formatClock(job.duration_s) : ""}
                    {job.duration_s && job.price_cents ? ", " : ""}
                    {job.price_cents ? formatEur(job.price_cents) : ""}
                  </span>
                </span>
                <ChevronRight size={18} className="shrink-0 text-line-strong group-hover:text-fg" aria-hidden="true" />
              </button>
              <button
                type="button"
                className="btn btn-quiet btn-icon mr-2 shrink-0 hover:!bg-danger-tint hover:!text-danger sm:mr-3"
                aria-label={`Delete ${job.filename}`}
                onClick={() => setDeleting(job)}
              >
                <Trash2 size={16} aria-hidden="true" />
              </button>
            </li>
          ))}
        </ul>
      )}

      <ConfirmDialog
        open={Boolean(deleting)}
        title="Delete this project?"
        body={
          <>
            <strong className="font-semibold text-fg">{deleting?.filename}</strong> and everything made from
            it, including the dubbed video, will be removed. This can't be undone.
          </>
        }
        confirmLabel="Delete project"
        cancelLabel="Keep it"
        danger
        onClose={() => setDeleting(null)}
        onConfirm={() => {
          if (deleting) onDelete(deleting.id);
          setDeleting(null);
        }}
      />
    </div>
  );
}
