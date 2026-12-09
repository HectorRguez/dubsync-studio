import { useState } from "react";
import { ArrowLeft, RotateCcw, Trash2 } from "lucide-react";
import { formatEur } from "../../api";
import {
  STAGE_COPY,
  STAGE_ORDER,
  formatClock,
  hasFinalCut,
  isWorking,
  languageName,
} from "../../lib/format";
import type { StepKey } from "../../lib/route";
import type {
  JobRecord,
  LanguageOption,
  PricingModelInfo,
  SpeechSegment,
  StageName,
} from "../../types";
import { ConfirmDialog } from "../ui/Dialog";
import { CompareView } from "./CompareView";
import { Journey, type JourneyStep } from "./Journey";
import { PayStep } from "./PayStep";
import { ProcessingView } from "./ProcessingView";
import { ScriptStep } from "./ScriptStep";
import { TechnicalDetails } from "./TechnicalDetails";
import { VoiceStep } from "./VoiceStep";

interface ProjectWorkspaceProps {
  job: JobRecord;
  languages: LanguageOption[];
  requestedStep?: StepKey;
  onSelectStep: (step: StepKey) => void;
  onBack: () => void;
  balanceCents: number;
  pricing: PricingModelInfo;
  paying: boolean;
  saving: boolean;
  running: boolean;
  cancelling: boolean;
  regeneratingSpeaker: string | null;
  onPayWithBalance: () => void;
  onOpenTopUp: (needCents: number) => void;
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
  onCancel: () => void;
  onDelete: () => void;
}

/** Which step a project is at, going only by what the job record says. */
function naturalStep(job: JobRecord): StepKey | null {
  if (job.status === "awaiting_payment") return "pay";
  if (isWorking(job)) return null;
  if (job.status === "awaiting_review") return job.voice_approved ? "script" : "voice";
  if (hasFinalCut(job)) return "compare";
  if (job.segments.length > 0) return job.voice_approved ? "script" : "voice";
  return null;
}

/** While it works: is it preparing the review, or making the final dub? */
function workingToward(job: JobRecord): StepKey {
  const stage =
    job.stages.find((s) => s.status === "running")?.name ??
    job.current_stage ??
    job.options.start_from_stage ??
    "stems";
  return STAGE_ORDER.indexOf(stage) <= 1 ? "voice" : "compare";
}

export function ProjectWorkspace({
  job,
  languages,
  requestedStep,
  onSelectStep,
  onBack,
  balanceCents,
  pricing,
  paying,
  saving,
  running,
  cancelling,
  regeneratingSpeaker,
  onPayWithBalance,
  onOpenTopUp,
  onSavePlan,
  onRegenerateVoice,
  onRunFrom,
  onCancel,
  onDelete,
}: ProjectWorkspaceProps) {
  const [confirmDelete, setConfirmDelete] = useState(false);

  const working = isWorking(job);
  const finished = hasFinalCut(job);
  const stopped = job.status === "failed" || job.status === "cancelled";
  const reviewable = !working && job.status !== "awaiting_payment" && job.segments.length > 0;
  const needsPay = job.status === "awaiting_payment";
  // Paying is a step only while it is still to do; afterwards the fee shows under the title.
  const showPay = needsPay;

  const available: Record<StepKey, boolean> = {
    pay: needsPay,
    voice: reviewable,
    script: reviewable,
    compare: finished && !working,
  };

  const natural = naturalStep(job);
  const viewing: StepKey | null = working
    ? null
    : requestedStep && available[requestedStep]
      ? requestedStep
      : natural;
  const marker: StepKey | null = working ? workingToward(job) : natural;

  const order: StepKey[] = ["pay", "voice", "script", "compare"];
  const markerIdx = marker ? order.indexOf(marker) : -1;
  const labels: Record<StepKey, string> = {
    pay: "Pay",
    voice: "Voice check",
    script: "Script check",
    compare: "Dub & compare",
  };
  const isDone = (key: StepKey): boolean => {
    if (key === "pay") return !needsPay;
    if (key === "voice") return Boolean(job.voice_approved) || finished;
    if (key === "script") return Boolean(job.script_approved) || finished;
    return job.status === "completed";
  };

  const steps: JourneyStep[] = order
    .filter((key) => key !== "pay" || showPay)
    .map((key) => {
      const idx = order.indexOf(key);
      const current = key === marker;
      return {
        key,
        label: labels[key],
        state: current && !(key === "compare" && isDone(key))
          ? "current"
          : isDone(key) || markerIdx > idx
            ? "done"
            : "ahead",
        busy: working && current,
        available: available[key],
      };
    });

  const failedStage = job.stages.find((s) => s.status === "failed");
  const resumeStage: StageName =
    failedStage?.name ??
    job.stages.find((s) => s.status !== "completed" && s.status !== "skipped")?.name ??
    "stems";
  // Trying again before the review exists should still stop for the review.
  const resumeStop: StageName | null =
    STAGE_ORDER.indexOf(resumeStage) <= 1 && job.segments.length === 0 ? "director" : null;

  const keptWork = job.segments.length > 0;
  const failedWhile = failedStage ? STAGE_COPY[failedStage.name].now.toLowerCase() : null;
  // Mirrors the server: a failed dub is refunded when it was paid from the balance and never
  // delivered a final video.
  const refundDue = Boolean(job.paid) && (job.balance_used_cents ?? 0) > 0 && !finished;

  const meta = [
    `${languageName(job.options.source_lang, languages)} to ${languageName(job.options.target_lang, languages)}`,
    job.options.accent,
  ].filter(Boolean);

  return (
    <div>
      <button
        type="button"
        onClick={onBack}
        className="-ml-1 inline-flex items-center gap-1.5 rounded-key px-1 text-[13.5px] font-semibold text-muted hover:text-fg"
      >
        <ArrowLeft size={15} aria-hidden="true" />
        Projects
      </button>

      <div className="mt-3 flex items-start justify-between gap-4">
        <div className="min-w-0">
          <h1 className="display break-words text-[26px] sm:text-[32px]" title={job.filename}>
            {/* Let long file names wrap at their own punctuation instead of mid-word. */}
            {job.filename.replace(/([_\-.])/g, "$1\u200b")}
          </h1>
          <p className="mt-2 flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[14px] text-muted">
            <span>{meta.join(", ")}</span>
            {job.duration_s ? <span className="figure text-[13px]">{formatClock(job.duration_s)}</span> : null}
            {job.paid && job.price_cents ? (
              <span className="figure text-[13px]">{formatEur(job.price_cents)} paid</span>
            ) : null}
            {job.mock_mode && <span className="chip">Practice mode</span>}
          </p>
        </div>
        <button
          type="button"
          className="btn btn-quiet btn-icon shrink-0 hover:!bg-danger-tint hover:!text-danger"
          aria-label="Delete project"
          title="Delete project"
          onClick={() => setConfirmDelete(true)}
        >
          <Trash2 size={17} aria-hidden="true" />
        </button>
      </div>

      <div className="mt-7 border-y border-line py-4 sm:py-5">
        <Journey steps={steps} viewing={viewing} onSelect={onSelectStep} />
      </div>

      <div className="mt-8 sm:mt-10">
        {stopped && (
          <div
            className={`mx-auto mb-8 max-w-[760px] rounded-card p-5 sm:p-6 ${
              job.status === "failed" ? "bg-danger-tint" : "border border-line bg-surface"
            }`}
            role={job.status === "failed" ? "alert" : undefined}
          >
            <h2 className="display text-[21px]">
              {job.status === "failed" ? "The dub stopped before it finished" : "This dub was cancelled"}
            </h2>
            <p className="mt-2 text-[14.5px] text-fg/80">
              {job.status === "failed" ? (
                <>
                  Something went wrong on our side{failedWhile ? ` while ${failedWhile}` : ""}.{" "}
                  {keptWork ? "The voice and script you checked are kept. " : ""}
                  {refundDue ? "The fee goes back to your balance automatically. " : ""}
                  You can try again from where it stopped.
                </>
              ) : (
                <>
                  {keptWork ? "The voice and script are kept. " : "Nothing was lost. "}
                  You can pick it up again from where it stopped.
                </>
              )}
            </p>
            {job.status === "failed" && job.error && (
              <details className="mt-3">
                <summary className="inline-block text-[13.5px] font-semibold text-danger underline decoration-danger/40 underline-offset-4">
                  Show the error
                </summary>
                <p className="figure mt-2 break-words rounded-key bg-black/30 p-3 text-[12.5px] leading-relaxed text-fg/80">
                  {job.error}
                </p>
              </details>
            )}
            <button
              type="button"
              className="btn btn-primary mt-4"
              disabled={running}
              onClick={() => void onRunFrom(resumeStage, resumeStop).catch(() => {})}
            >
              <RotateCcw size={16} aria-hidden="true" />
              {job.status === "failed" ? "Try again" : "Pick it up again"}
            </button>
          </div>
        )}

        {working ? (
          <ProcessingView job={job} cancelling={cancelling} onCancel={onCancel} />
        ) : viewing === "pay" ? (
          <PayStep
            job={job}
            languages={languages}
            balanceCents={balanceCents}
            pricing={pricing}
            paying={paying}
            onPayWithBalance={onPayWithBalance}
            onOpenTopUp={onOpenTopUp}
          />
        ) : viewing === "voice" ? (
          <VoiceStep
            job={job}
            saving={saving}
            regeneratingSpeaker={regeneratingSpeaker}
            onSavePlan={onSavePlan}
            onRegenerateVoice={onRegenerateVoice}
            onContinue={() => onSelectStep("script")}
          />
        ) : viewing === "script" ? (
          <ScriptStep
            job={job}
            languages={languages}
            running={running}
            onSavePlan={onSavePlan}
            onRunFrom={onRunFrom}
          />
        ) : viewing === "compare" ? (
          <CompareView job={job} languages={languages} onEditScript={() => onSelectStep("script")} />
        ) : null}
      </div>

      <TechnicalDetails
        job={job}
        busy={saving || running || paying || cancelling}
        onRunFrom={(stage) => void onRunFrom(stage, null).catch(() => {})}
      />

      <ConfirmDialog
        open={confirmDelete}
        title="Delete this project?"
        body={
          <>
            <strong className="font-semibold text-fg">{job.filename}</strong> and everything made from it,
            including the dubbed video, will be removed. This can't be undone.
          </>
        }
        confirmLabel="Delete project"
        cancelLabel="Keep it"
        danger
        onClose={() => setConfirmDelete(false)}
        onConfirm={() => {
          setConfirmDelete(false);
          onDelete();
        }}
      />
    </div>
  );
}
