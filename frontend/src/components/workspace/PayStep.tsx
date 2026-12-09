import { ShieldCheck } from "lucide-react";
import { formatEur } from "../../api";
import { formatClock, languageName } from "../../lib/format";
import type { JobRecord, LanguageOption, PricingModelInfo } from "../../types";
import { Spinner } from "../ui/bits";

interface PayStepProps {
  job: JobRecord;
  languages: LanguageOption[];
  balanceCents: number;
  pricing: PricingModelInfo;
  paying: boolean;
  onPayWithBalance: () => void;
  onOpenTopUp: (needCents: number) => void;
}

/** The fee, written out like a receipt, with one thing to press. */
export function PayStep({
  job,
  languages,
  balanceCents,
  pricing,
  paying,
  onPayWithBalance,
  onOpenTopUp,
}: PayStepProps) {
  const billedMin = Math.max(1, job.billed_minutes ?? 1);
  const priceCents = Math.max(1, job.price_cents ?? billedMin * pricing.price_per_minute_cents);
  const hasEnough = balanceCents >= priceCents;
  const missingCents = Math.max(0, priceCents - balanceCents);
  const guided = job.options.stop_after_stage === "director";

  return (
    <div className="mx-auto max-w-[520px]">
      <h2 className="display text-[32px] sm:text-[38px]">Confirm the dubbing fee</h2>
      <p className="mt-2.5 text-muted">
        One fee covers the whole job: the voice sample, the script, the dubbed audio and the lip-synced video.
      </p>

      <div className="card mt-7 p-5 sm:p-6">
        <dl className="slip">
          <div>
            <dt>Video</dt>
            <dd className="min-w-0 truncate" title={job.filename}>
              {job.filename}
            </dd>
          </div>
          <div>
            <dt>Language</dt>
            <dd>
              {languageName(job.options.source_lang, languages)} to{" "}
              {languageName(job.options.target_lang, languages)}
            </dd>
          </div>
          <div>
            <dt>Length</dt>
            <dd className="figure font-normal">
              {job.duration_s && job.duration_s > 0 ? formatClock(job.duration_s) : "under 1:00"}
            </dd>
          </div>
          <div>
            <dt>Billed</dt>
            <dd className="figure font-normal">
              {billedMin} min × {formatEur(pricing.price_per_minute_cents)}
            </dd>
          </div>
          <div className="slip-total slip-tear">
            <dt>Total</dt>
            <dd>{formatEur(priceCents)}</dd>
          </div>
        </dl>

        <dl className="mt-4 space-y-1.5 px-4 text-[14px]">
          <div className="flex justify-between gap-4 text-muted">
            <dt>Your balance</dt>
            <dd className="figure text-ink">{formatEur(balanceCents)}</dd>
          </div>
          <div className="flex justify-between gap-4 text-muted">
            <dt>{hasEnough ? "Balance after paying" : "Short by"}</dt>
            <dd className={`figure ${hasEnough ? "text-ink" : "text-danger"}`}>
              {formatEur(hasEnough ? balanceCents - priceCents : missingCents)}
            </dd>
          </div>
        </dl>

        <div className="mt-6">
          {hasEnough ? (
            <button
              type="button"
              className="btn btn-primary btn-lg btn-wide"
              disabled={paying}
              onClick={onPayWithBalance}
            >
              {paying && <Spinner />}
              {paying ? "Paying" : `Pay ${formatEur(priceCents)} from balance`}
            </button>
          ) : (
            <button
              type="button"
              className="btn btn-primary btn-lg btn-wide"
              onClick={() => onOpenTopUp(missingCents)}
            >
              Top up {formatEur(missingCents)} to continue
            </button>
          )}
        </div>

        <p className="mt-4 flex items-start gap-2.5 text-[13.5px] text-muted">
          <ShieldCheck size={17} className="mt-0.5 shrink-0 text-good" aria-hidden="true" />
          If the dub fails, the full fee goes back to your balance automatically.
        </p>
      </div>

      <p className="mt-5 text-center text-[13.5px] text-muted">
        {guided
          ? "After paying, a voice sample and the translated script are prepared for you to check."
          : "After paying, the video is dubbed straight through."}{" "}
        {hasEnough && (
          <button type="button" className="link" onClick={() => onOpenTopUp(0)}>
            Top up balance
          </button>
        )}
      </p>
    </div>
  );
}
