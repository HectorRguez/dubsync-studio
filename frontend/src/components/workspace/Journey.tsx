import { Check } from "lucide-react";
import type { StepKey } from "../../lib/route";
import { Spinner } from "../ui/bits";

export interface JourneyStep {
  key: StepKey;
  label: string;
  /** done: behind you. current: where the project is. ahead: not yet. */
  state: "done" | "current" | "ahead";
  /** Something is being worked on at this step right now. */
  busy?: boolean;
  /** Can be opened from here. */
  available: boolean;
}

interface JourneyProps {
  steps: JourneyStep[];
  /** The step on screen, which may be an earlier one being revisited. */
  viewing: StepKey | null;
  onSelect: (key: StepKey) => void;
}

/** The whole job on one line: pay, check the voice, check the script, compare. */
export function Journey({ steps, viewing, onSelect }: JourneyProps) {
  return (
    <ol className="flex items-start" aria-label="Steps">
      {steps.map((step, idx) => {
        const isViewing = step.key === viewing;
        const dot = (
          <span
            className={`figure grid h-7 w-7 shrink-0 place-items-center rounded-full text-[13px] font-medium transition-colors ${
              step.state === "done"
                ? "bg-accent-soft text-accent-bright"
                : step.state === "current"
                  ? "bg-accent text-white"
                  : "border border-line-strong bg-canvas text-muted"
            }`}
          >
            {step.busy ? (
              <Spinner size={14} />
            ) : step.state === "done" ? (
              <Check size={14} strokeWidth={3} aria-hidden="true" />
            ) : (
              idx + 1
            )}
          </span>
        );
        const label = (
          <span
            className={`relative text-[12.5px] leading-tight sm:text-[14.5px] ${
              isViewing || step.state === "current" ? "font-semibold text-fg" : "font-medium text-muted"
            }`}
          >
            {step.label}
            {isViewing && (
              <span className="absolute inset-x-0 -bottom-1.5 h-[3px] rounded-full bg-accent-bright" aria-hidden="true" />
            )}
          </span>
        );
        const inner = (
          <>
            {dot}
            {label}
          </>
        );
        const layout =
          "flex flex-col items-center gap-1.5 text-center sm:flex-row sm:gap-2.5 sm:text-left rounded-key";

        return (
          <li
            key={step.key}
            className="flex min-w-0 flex-1 items-start last:flex-none sm:items-center"
            aria-current={step.state === "current" ? "step" : undefined}
          >
            {step.available && !isViewing ? (
              <button
                type="button"
                onClick={() => onSelect(step.key)}
                className={`${layout} group max-sm:w-[66px] [&>span:last-child]:hover:text-fg`}
              >
                {inner}
              </button>
            ) : (
              <span className={`${layout} max-sm:w-[66px]`}>{inner}</span>
            )}
            {idx < steps.length - 1 && (
              <span
                aria-hidden="true"
                className={`mx-0.5 mt-3.5 h-px min-w-3 flex-1 sm:mx-4 sm:mt-0 ${
                  step.state === "done" ? "bg-accent/60" : "bg-line-strong"
                }`}
              />
            )}
          </li>
        );
      })}
    </ol>
  );
}
