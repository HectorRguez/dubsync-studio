import { useState } from "react";
import { Bell, BellOff, BellRing, Check, ChevronDown } from "lucide-react";
import { useElapsed, useNotifyPreference } from "../../lib/attention";
import { STAGE_COPY, STAGE_ORDER, formatClock } from "../../lib/format";
import type { JobRecord, StageName } from "../../types";
import { ConfirmDialog } from "../ui/Dialog";
import { Spinner } from "../ui/bits";

interface ProcessingViewProps {
  job: JobRecord;
  cancelling: boolean;
  onCancel: () => void;
}

/** What is happening right now, in one sentence, and how far along it is. */
export function ProcessingView({ job, cancelling, onCancel }: ProcessingViewProps) {
  const [logsOpen, setLogsOpen] = useState(false);
  const [confirmCancel, setConfirmCancel] = useState(false);

  const queued = job.status === "queued";
  const runningStage = job.stages.find((s) => s.status === "running");
  const currentName: StageName | null =
    runningStage?.name ?? job.current_stage ?? job.stages.find((s) => s.status === "pending")?.name ?? null;
  const copy = currentName ? STAGE_COPY[currentName] : null;

  // Only the stages this run will actually reach.
  const from = STAGE_ORDER.indexOf(job.options.start_from_stage ?? "stems");
  const untilName = job.options.stop_after_stage ?? "lipsync";
  const until = STAGE_ORDER.indexOf(untilName);
  const stages = job.stages.filter((s) => {
    const i = STAGE_ORDER.indexOf(s.name);
    return i >= Math.max(0, from) && i <= (until === -1 ? STAGE_ORDER.length - 1 : until);
  });
  const pausesForReview = untilName === "director";
  const elapsed = useElapsed(queued ? null : runningStage?.started_at);
  const [notify, setNotify] = useNotifyPreference();
  const progress = Math.max(2, Math.min(100, job.progress));

  const headline = queued
    ? job.queue_position
      ? `Waiting for a free render slot, number ${job.queue_position} in line`
      : "Getting ready to start"
    : (copy?.now ?? "Working on your video");
  const detail = queued
    ? "It starts by itself as soon as the studio is free."
    : (copy?.detail ?? "This usually takes a few minutes.");

  return (
    <div className="mx-auto max-w-[640px]">
      <div className="card p-6 sm:p-9">
        <div className="flex items-center gap-2.5 text-[13.5px] font-semibold text-muted" role="status">
          <span
            className="h-2 w-2 rounded-full bg-accent-bright"
            style={{ animation: "pulse-dot 1.4s ease-in-out infinite" }}
          />
          {queued ? "In the queue" : "In progress"}
        </div>
        <h2 className="display mt-3 text-[26px] sm:text-[32px]">{headline}</h2>
        <p className="mt-3 text-muted">{detail}</p>

        <div className="mt-7 flex items-center gap-4">
          <div
            className="progress"
            role="progressbar"
            aria-valuenow={Math.round(job.progress)}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-label="Overall progress"
          >
            <span style={{ width: `${progress}%` }} />
          </div>
          <span className="figure w-11 shrink-0 text-right text-[14px]">{Math.round(job.progress)}%</span>
        </div>
        {elapsed != null && (
          <p className="mt-2 text-[13px] text-muted">
            <span className="figure">{formatClock(elapsed)}</span> on this step so far
          </p>
        )}

        <ol className="mt-7 space-y-3.5">
          {stages.map((stage) => {
            const done = stage.status === "completed" || stage.status === "skipped";
            const active = stage.status === "running";
            return (
              <li key={stage.name} className="flex items-center gap-3">
                <span
                  className={`grid h-6 w-6 shrink-0 place-items-center rounded-full ${
                    done ? "bg-accent-soft text-accent-bright" : active ? "bg-accent text-white" : "border border-line-strong"
                  }`}
                >
                  {done ? (
                    <Check size={13} strokeWidth={3} aria-hidden="true" />
                  ) : active ? (
                    <Spinner size={13} />
                  ) : null}
                </span>
                <span className={`flex-1 text-[14.5px] ${active ? "font-semibold" : done ? "" : "text-muted"}`}>
                  {STAGE_COPY[stage.name].short}
                </span>
                {stage.duration_s != null && done && (
                  <span className="figure text-[12.5px] text-muted">{Math.round(stage.duration_s)}s</span>
                )}
              </li>
            );
          })}
        </ol>

        <div className="mt-7 border-t border-line pt-5">
          <p className="text-[13.5px] text-muted">
            {pausesForReview
              ? "It pauses here when the voice sample and script are ready for you. "
              : "The before and after comparison opens here when it's done. "}
            You don't have to wait on this page: the work carries on without it, and the tab title
            shows the progress.
          </p>
          {notify !== "unsupported" && (
            <div className="mt-4 flex flex-wrap items-center gap-x-3 gap-y-2">
              {notify === "on" ? (
                <>
                  <span className="inline-flex items-center gap-2 text-[13.5px] font-semibold text-good">
                    <BellRing size={16} aria-hidden="true" />
                    You'll get a notification when it needs you
                  </span>
                  <button type="button" className="btn btn-quiet btn-sm" onClick={() => setNotify(false)}>
                    <BellOff size={15} aria-hidden="true" />
                    Turn off
                  </button>
                  <span className="basis-full text-[13px] text-muted">
                    Keep this tab open in the background for it to arrive.
                  </span>
                </>
              ) : notify === "blocked" ? (
                <span className="text-[13.5px] text-muted">
                  Notifications are blocked for this site in your browser settings.
                </span>
              ) : (
                <button type="button" className="btn btn-secondary btn-sm" onClick={() => setNotify(true)}>
                  <Bell size={15} aria-hidden="true" />
                  Notify me when it needs me
                </button>
              )}
            </div>
          )}
        </div>
      </div>

      <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
        <button
          type="button"
          className="btn btn-quiet btn-sm"
          aria-expanded={logsOpen}
          onClick={() => setLogsOpen((v) => !v)}
        >
          <ChevronDown
            size={15}
            aria-hidden="true"
            className={`transition-transform ${logsOpen ? "rotate-180" : ""}`}
          />
          {logsOpen ? "Hide the technical log" : "Show the technical log"}
        </button>
        <button
          type="button"
          className="btn btn-danger-quiet btn-sm"
          disabled={cancelling}
          onClick={() => setConfirmCancel(true)}
        >
          Cancel dubbing
        </button>
      </div>

      {logsOpen && (
        <div className="mt-2 rounded-card bg-screen p-4 text-screen-text">
          {runningStage?.message && (
            <p className="mb-2.5 border-b border-screen-line pb-2.5 text-[13px] text-screen-muted">
              {runningStage.message}
            </p>
          )}
          <div className="figure max-h-72 space-y-0.5 overflow-y-auto text-[12px] leading-relaxed">
            {job.logs.length === 0 ? (
              <p className="text-screen-muted">Nothing logged yet.</p>
            ) : (
              job.logs.slice(-60).map((line, i) => (
                <p key={`${i}-${line.slice(0, 16)}`} className="break-all">
                  {line}
                </p>
              ))
            )}
          </div>
        </div>
      )}

      <ConfirmDialog
        open={confirmCancel}
        title="Cancel this dubbing?"
        body="The work stops where it is. You can start it again later from the project page."
        confirmLabel="Cancel dubbing"
        cancelLabel="Keep going"
        danger
        busy={cancelling}
        onClose={() => setConfirmCancel(false)}
        onConfirm={() => {
          onCancel();
          setConfirmCancel(false);
        }}
      />
    </div>
  );
}
