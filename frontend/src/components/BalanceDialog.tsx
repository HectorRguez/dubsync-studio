import { useEffect, useId, useState, type FormEvent } from "react";
import { ChevronDown } from "lucide-react";
import { formatEur } from "../api";
import type { PricingModelInfo, TopUpPackInfo } from "../types";
import { Dialog } from "./ui/Dialog";
import { Spinner } from "./ui/bits";

export type TopUpChoice = { pack_id: string } | { amount_cents: number };

interface BalanceDialogProps {
  open: boolean;
  onClose: () => void;
  balanceCents: number;
  /** How much more is needed for the video that was about to be paid for. */
  needCents?: number;
  pricing: PricingModelInfo;
  packs: TopUpPackInfo[];
  stripeEnabled: boolean;
  /** Resolves to an error message, or to nothing once checkout takes over. */
  onTopUp: (choice: TopUpChoice) => Promise<string | void>;
}

const wholeEuros = (cents: number) => `€${Math.round(cents / 100)}`;

/** Add money to the balance: press an amount, or name one, and go to checkout. */
export function BalanceDialog({
  open,
  onClose,
  balanceCents,
  needCents = 0,
  pricing,
  packs,
  stripeEnabled,
  onTopUp,
}: BalanceDialogProps) {
  const [busyKey, setBusyKey] = useState("");
  const [error, setError] = useState("");
  const [customOpen, setCustomOpen] = useState(false);
  const [amountEur, setAmountEur] = useState("");
  const rangeId = useId();

  useEffect(() => {
    if (!open) {
      setError("");
      setCustomOpen(false);
      setAmountEur("");
    }
  }, [open]);

  const short = needCents > 0;
  // Whole amounts only: nobody tops up by cents.
  const customCents = Number(amountEur) * 100;
  const customValid =
    amountEur.trim() !== "" &&
    Number.isFinite(customCents) &&
    customCents >= pricing.min_topup_cents &&
    customCents <= pricing.max_topup_cents;
  const outOfRange = amountEur.trim() !== "" && !customValid;
  const perMinute = Math.max(1, pricing.price_per_minute_cents);

  const pay = async (key: string, choice: TopUpChoice) => {
    if (busyKey) return;
    setError("");
    setBusyKey(key);
    try {
      const problem = await onTopUp(choice);
      if (problem) setError(problem);
    } finally {
      setBusyKey("");
    }
  };

  const payCustom = (e: FormEvent) => {
    e.preventDefault();
    if (customValid) void pay("custom", { amount_cents: customCents });
  };

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title={short ? "Add balance to continue" : "Top up your balance"}
      locked={Boolean(busyKey)}
    >
      <dl className="slip mb-6 mt-5">
        {short && (
          <div>
            <dt>Dubbing fee</dt>
            <dd className="figure">{formatEur(balanceCents + needCents)}</dd>
          </div>
        )}
        <div className={short ? undefined : "slip-total"}>
          <dt>Your balance</dt>
          <dd className={short ? "figure" : undefined}>{formatEur(balanceCents)}</dd>
        </div>
        {short && (
          <div className="slip-total slip-tear">
            <dt>Still needed</dt>
            <dd>{formatEur(needCents)}</dd>
          </div>
        )}
      </dl>

      <h3 className="mb-2 text-[13px] font-semibold">Choose an amount</h3>
      <ul className="grid grid-cols-3 gap-2">
        {packs.map((pack) => {
          const tooSmall = short && pack.amount_cents < needCents;
          return (
            <li key={pack.id}>
              <button
                type="button"
                className="btn btn-secondary btn-wide h-auto min-h-[68px] flex-col gap-0.5 px-2 hover:!border-accent-bright"
                disabled={Boolean(busyKey)}
                aria-label={`Add ${wholeEuros(pack.amount_cents)}${tooSmall ? " (not enough for this video)" : ""}`}
                onClick={() => void pay(pack.id, { pack_id: pack.id })}
              >
                <strong className="figure text-[22px] font-medium leading-tight tracking-tight">
                  {busyKey === pack.id ? <Spinner size={20} /> : wholeEuros(pack.amount_cents)}
                </strong>
                <span className="text-[12px] font-medium text-muted">
                  {tooSmall ? "Not enough" : `about ${pack.estimated_minutes} min`}
                </span>
              </button>
            </li>
          );
        })}
      </ul>

      <button
        type="button"
        className="mt-2.5 flex min-h-[46px] w-full items-center justify-between rounded-key border border-line-strong bg-surface px-3.5 text-[14px] font-semibold text-muted transition-colors hover:border-accent-bright hover:text-fg"
        aria-expanded={customOpen}
        aria-controls={`${rangeId}-form`}
        onClick={() => setCustomOpen((v) => !v)}
      >
        Another amount
        <ChevronDown
          size={16}
          aria-hidden="true"
          className={`transition-transform ${customOpen ? "rotate-180" : ""}`}
        />
      </button>

      <form id={`${rangeId}-form`} hidden={!customOpen} onSubmit={payCustom} className="mt-2.5">
        <div className="flex items-start gap-2">
          <div className="relative flex-1">
            <span className="figure pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 text-muted" aria-hidden="true">
              €
            </span>
            <input
              aria-label="Amount in euros"
              aria-describedby={rangeId}
              aria-invalid={outOfRange || undefined}
              type="text"
              inputMode="numeric"
              pattern="[0-9]*"
              autoComplete="off"
              maxLength={4}
              placeholder="15"
              className="input figure pl-8"
              value={amountEur}
              disabled={Boolean(busyKey)}
              onChange={(e) => setAmountEur(e.target.value.replace(/\D/g, ""))}
            />
          </div>
          <button type="submit" className="btn btn-primary" disabled={Boolean(busyKey) || !customValid}>
            {busyKey === "custom" ? <Spinner /> : null}
            {customValid ? `Add ${wholeEuros(customCents)}` : "Add"}
          </button>
        </div>
        <p id={rangeId} className={`mt-1.5 text-[13px] ${outOfRange ? "text-danger" : "text-muted"}`}>
          Between {wholeEuros(pricing.min_topup_cents)} and {wholeEuros(pricing.max_topup_cents)}
          {customValid && `, about ${Math.floor(customCents / perMinute)} minutes of video`}.
        </p>
      </form>

      {error && (
        <p className="notice notice-error mt-4" role="alert">
          {error}
        </p>
      )}

      <p className="mt-5 text-[13px] text-muted">
        {stripeEnabled
          ? `Paid by card through Stripe. Dubbing costs ${formatEur(perMinute)} per started minute, and your balance never expires.`
          : `Card payments are not switched on for this studio yet. Dubbing costs ${formatEur(perMinute)} per started minute, and any welcome credit works straight away.`}
      </p>
    </Dialog>
  );
}
