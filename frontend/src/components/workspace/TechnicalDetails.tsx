import { useState } from "react";
import { ChevronDown, RotateCcw } from "lucide-react";
import { STAGE_COPY } from "../../lib/format";
import type { JobRecord, StageName, StageState } from "../../types";
import { ConfirmDialog } from "../ui/Dialog";

interface TechnicalDetailsProps {
  job: JobRecord;
  busy: boolean;
  onRunFrom: (stage: StageName) => void;
}

const STATUS_COPY: Record<StageState["status"], string> = {
  pending: "Not run",
  running: "Running",
  completed: "Done",
  skipped: "Skipped",
  failed: "Failed",
};

/** Engine names, timings, costs and logs: here for whoever wants them, closed for everyone else. */
export function TechnicalDetails({ job, busy, onRunFrom }: TechnicalDetailsProps) {
  const [open, setOpen] = useState(false);
  const [rerun, setRerun] = useState<StageState | null>(null);

  const active = job.status === "running" || job.status === "queued";
  const telemetry = job.telemetry;
  const totalUsd = telemetry
    ? telemetry.vertex_director_cost_usd + telemetry.vertex_tts_cost_usd + telemetry.l4_estimated_cost_usd
    : 0;

  const canRerun = (name: StageName): boolean => {
    if (active || busy || job.status === "awaiting_payment") return false;
    if (name === "stems") return true;
    if (name === "director") {
      return Boolean(job.artifacts["vocals_stem.wav"]) || job.stages[0]?.status === "completed";
    }
    if (name === "voice") return job.segments.length > 0 || job.stages[1]?.status === "completed";
    if (name === "lipsync") {
      return Boolean(job.artifacts["dubbed_audio.wav"]) || job.stages[2]?.status === "completed";
    }
    return false;
  };

  const facts: [string, string][] = [["Project ID", job.id]];
  if (telemetry?.engine_mode) facts.push(["Engine mode", telemetry.engine_mode]);
  if (telemetry && telemetry.l4_gpu_s > 0) facts.push(["GPU time", `${telemetry.l4_gpu_s.toFixed(1)} s`]);
  if (telemetry?.cold_start_s != null) facts.push(["Worker start-up", `${telemetry.cold_start_s.toFixed(1)} s`]);
  if (totalUsd > 0) facts.push(["Estimated compute cost", `$${totalUsd.toFixed(4)}`]);
  if (telemetry?.ambience_leveler_applied != null) {
    facts.push(["Ambience leveller", telemetry.ambience_leveler_applied ? "Applied" : "Not needed"]);
  }
  if (telemetry?.music_rms_db != null && telemetry?.crowd_rms_db != null) {
    facts.push([
      "Stem levels",
      `music ${telemetry.music_rms_db.toFixed(1)} dB, crowd ${telemetry.crowd_rms_db.toFixed(1)} dB`,
    ]);
  }
  if (telemetry?.spans_rendered != null) facts.push(["Lip-sync spans", String(telemetry.spans_rendered)]);
  facts.push(["Master loudness", `${job.options.target_lufs} LUFS`]);
  if (job.mock_mode) facts.push(["Practice mode", "On"]);

  return (
    <section className="mt-14 border-t border-line">
      <button
        type="button"
        className="flex min-h-[52px] w-full items-center justify-between text-left text-[14px] font-semibold text-muted hover:text-ink"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
      >
        Technical details
        <ChevronDown size={17} aria-hidden="true" className={`transition-transform ${open ? "rotate-180" : ""}`} />
      </button>

      {open && (
        <div className="grid grid-cols-1 gap-8 pb-4 pt-2 lg:grid-cols-2">
          <div>
            <dl className="slip">
              {facts.map(([k, v]) => (
                <div key={k}>
                  <dt>{k}</dt>
                  <dd className="figure text-[13px] font-normal">{v}</dd>
                </div>
              ))}
            </dl>

            <h4 className="mb-2 mt-6 text-[13px] font-semibold">Stages</h4>
            <ol className="divide-y divide-line rounded-key border border-line bg-sheet">
              {job.stages.map((stage, idx) => (
                <li key={stage.name} className="flex items-start gap-3 px-4 py-3">
                  <span className="figure pt-0.5 text-[13px] text-muted">{idx + 1}</span>
                  <div className="min-w-0 flex-1">
                    <p className="text-[14px] font-semibold">
                      {stage.label}{" "}
                      <span className="font-normal text-muted">· {STAGE_COPY[stage.name].short}</span>
                    </p>
                    <p className="text-[13px] text-muted">
                      <span className={stage.status === "failed" ? "font-semibold text-danger" : ""}>
                        {STATUS_COPY[stage.status]}
                      </span>
                      {stage.duration_s != null && (
                        <span className="figure">, {stage.duration_s.toFixed(1)} s</span>
                      )}
                    </p>
                    {stage.message && <p className="mt-0.5 break-words text-[13px] text-muted">{stage.message}</p>}
                  </div>
                  {canRerun(stage.name) && (
                    <button
                      type="button"
                      className="btn btn-quiet btn-sm shrink-0"
                      onClick={() => setRerun(stage)}
                    >
                      <RotateCcw size={14} aria-hidden="true" />
                      Re-run
                    </button>
                  )}
                </li>
              ))}
            </ol>
          </div>

          <div>
            <h4 className="mb-2 text-[13px] font-semibold">Log</h4>
            <div className="figure max-h-[420px] space-y-0.5 overflow-y-auto rounded-key bg-screen p-4 text-[12px] leading-relaxed text-screen-text">
              {job.logs.length === 0 ? (
                <p className="text-screen-muted">Nothing logged yet.</p>
              ) : (
                job.logs.slice(-80).map((line, i) => (
                  <p key={`${i}-${line.slice(0, 16)}`} className="break-all">
                    {line}
                  </p>
                ))
              )}
            </div>
          </div>
        </div>
      )}

      <ConfirmDialog
        open={Boolean(rerun)}
        title="Re-run from this stage?"
        body={
          <>
            Everything from <strong className="font-semibold text-ink">{rerun?.label}</strong> onward runs
            again, straight through to the finished video. Results from those stages are replaced.
          </>
        }
        confirmLabel="Re-run"
        cancelLabel="Leave it"
        onClose={() => setRerun(null)}
        onConfirm={() => {
          if (rerun) onRunFrom(rerun.name);
          setRerun(null);
        }}
      />
    </section>
  );
}
