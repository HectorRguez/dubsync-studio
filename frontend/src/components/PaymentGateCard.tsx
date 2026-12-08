import { CheckCircle2, CreditCard, Sparkles, Wallet } from "lucide-react";
import { formatEur } from "../api";
import type { JobRecord, PricingModelInfo } from "../types";

interface PaymentGateCardProps {
  job: JobRecord;
  balanceCents: number;
  pricing: PricingModelInfo;
  paying: boolean;
  onPayWithBalance: () => void;
  onOpenTopUp: (needCents: number) => void;
}

function formatDuration(sec: number): string {
  if (!Number.isFinite(sec) || sec <= 0) return "≤ 1:00";
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export function PaymentGateCard({
  job,
  balanceCents,
  pricing,
  paying,
  onPayWithBalance,
  onOpenTopUp,
}: PaymentGateCardProps) {
  if (job.status !== "awaiting_payment" || job.paid) return null;

  const billedMin = Math.max(1, job.billed_minutes ?? 1);
  const priceCents = Math.max(1, job.price_cents ?? billedMin * pricing.price_per_minute_cents);
  const hasEnough = balanceCents >= priceCents;
  const missingCents = Math.max(0, priceCents - balanceCents);
  const remainingCents = Math.max(0, balanceCents - priceCents);

  return (
    <section className="studio-card border-emerald-500/45 bg-gradient-to-br from-studio-surface via-studio-surface to-emerald-950/20 p-5 space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <span className="inline-flex h-6 w-6 items-center justify-center rounded-full bg-emerald-500/20 text-xs font-bold text-emerald-300">
              €
            </span>
            <h2 className="text-sm font-semibold text-white">
              Confirm Per-Minute Dubbing Fee
            </h2>
            <span className="rounded-full bg-amber-500/20 px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-amber-300">
              Awaiting Payment
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            One fee covers the complete guided studio workflow: audio stem separation, Step 1 voice
            audition &amp; regeneration, Step 2 full script approval, and Step 3 before/after audio +
            TBDub lip-sync.
          </p>
        </div>

        <span className="rounded-lg border border-studio-border bg-studio-bg px-2.5 py-1 font-mono text-xs text-slate-300">
          #{job.id}
        </span>
      </div>

      {/* Receipt slip */}
      <dl className="grid grid-cols-1 gap-2 rounded-xl border border-studio-border bg-studio-bg/80 p-4 text-xs sm:grid-cols-4">
        <div>
          <dt className="text-slate-500">Video</dt>
          <dd className="mt-0.5 truncate font-medium text-white" title={job.filename}>
            {job.filename}
          </dd>
          <dd className="font-mono text-[11px] text-slate-400">
            {formatDuration(job.duration_s ?? 0)} ({billedMin} billed min)
          </dd>
        </div>

        <div>
          <dt className="text-slate-500">Per-Minute Rate</dt>
          <dd className="mt-0.5 font-mono font-medium text-slate-200">
            {formatEur(pricing.price_per_minute_cents)} / min
          </dd>
          <dd className="text-[11px] text-slate-400">
            {job.options.source_lang.toUpperCase()} &rarr; {job.options.target_lang.toUpperCase()} ({job.options.accent})
          </dd>
        </div>

        <div>
          <dt className="text-slate-500">Total Fee</dt>
          <dd className="mt-0.5 font-mono text-base font-bold text-white">
            {formatEur(priceCents)}
          </dd>
          <dd className="text-[11px] text-emerald-300/90">Auto-refunded if job fails</dd>
        </div>

        <div>
          <dt className="text-slate-500">Your Studio Balance</dt>
          <dd className="mt-0.5 font-mono text-base font-semibold text-emerald-300">
            {formatEur(balanceCents)}
          </dd>
          <dd className="font-mono text-[11px] text-slate-400">
            {hasEnough
              ? `After payment: ${formatEur(remainingCents)}`
              : `Short by ${formatEur(missingCents)}`}
          </dd>
        </div>
      </dl>

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-400">
          <span className="inline-flex items-center gap-1">
            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
            Step 1: Audition &amp; tweak voice
          </span>
          <span className="inline-flex items-center gap-1">
            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
            Step 2: Approve full script
          </span>
          <span className="inline-flex items-center gap-1">
            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
            Step 3: Before/after audio &amp; lip-sync
          </span>
        </div>

        <div className="flex items-center gap-2">
          {hasEnough ? (
            <button
              type="button"
              disabled={paying}
              onClick={onPayWithBalance}
              className="inline-flex items-center gap-2 rounded-lg bg-emerald-600 px-5 py-2.5 text-sm font-semibold text-white shadow-lg shadow-emerald-600/25 transition hover:bg-emerald-500 disabled:opacity-45"
            >
              <Sparkles className="h-4 w-4" />
              {paying
                ? "Processing Payment..."
                : `Pay ${formatEur(priceCents)} & Prepare Voice + Script`}
            </button>
          ) : (
            <button
              type="button"
              onClick={() => onOpenTopUp(missingCents)}
              className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-600/25 transition hover:bg-indigo-500"
            >
              <CreditCard className="h-4 w-4" />
              Add Balance ({formatEur(missingCents)} needed)
            </button>
          )}

          <button
            type="button"
            onClick={() => onOpenTopUp(0)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-studio-border bg-studio-elevated px-3 py-2.5 text-xs font-medium text-slate-300 hover:border-indigo-500/40 hover:text-white"
          >
            <Wallet className="h-3.5 w-3.5 text-emerald-400" />
            Top Up
          </button>
        </div>
      </div>
    </section>
  );
}
