import { useState, type FormEvent } from "react";
import { ChevronDown, CreditCard, Wallet, X } from "lucide-react";
import { formatEur } from "../api";
import type { PricingModelInfo, TopUpPackInfo } from "../types";

export type TopUpChoice = { pack_id: string } | { amount_cents: number };

interface BalanceDialogProps {
  open: boolean;
  onClose: () => void;
  balanceCents: number;
  needCents?: number;
  pricing: PricingModelInfo;
  packs: TopUpPackInfo[];
  stripeEnabled: boolean;
  onTopUp: (choice: TopUpChoice) => Promise<string | void>;
}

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

  if (!open) return null;

  const short = needCents > 0;
  const customCents = Number(amountEur) * 100;
  const customValid =
    amountEur.trim() !== "" &&
    Number.isFinite(customCents) &&
    customCents >= pricing.min_topup_cents &&
    customCents <= pricing.max_topup_cents;

  const triggerTopUp = async (key: string, choice: TopUpChoice) => {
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

  const handleCustomSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (customValid) {
      void triggerTopUp("custom", { amount_cents: customCents });
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-label="Add DubSync Balance"
    >
      <div className="studio-card relative w-full max-w-md border-indigo-500/40 p-6 space-y-4">
        <button
          type="button"
          onClick={() => !busyKey && onClose()}
          className="absolute right-4 top-4 rounded-lg p-1 text-slate-400 hover:bg-studio-elevated hover:text-white"
          aria-label="Close"
        >
          <X className="h-4 w-4" />
        </button>

        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-emerald-500/15 text-emerald-300">
            <Wallet className="h-5 w-5" />
          </div>
          <div>
            <h3 className="text-base font-semibold text-white">
              {short ? "Add Balance to Continue" : "Prepaid Studio Balance"}
            </h3>
            <p className="text-xs text-slate-400">
              {formatEur(pricing.price_per_minute_cents)} per billed minute &middot; Never expires
            </p>
          </div>
        </div>

        {/* audioepub-style balance slip */}
        <dl className="rounded-xl border border-studio-border bg-studio-bg/80 p-3.5 text-xs space-y-2">
          {short && (
            <div className="flex items-center justify-between text-slate-300">
              <dt>Video dubbing fee</dt>
              <dd className="font-mono font-medium">{formatEur(balanceCents + needCents)}</dd>
            </div>
          )}
          <div className="flex items-center justify-between text-slate-300">
            <dt>Current balance</dt>
            <dd className="font-mono font-semibold text-emerald-300">{formatEur(balanceCents)}</dd>
          </div>
          {short && (
            <div className="flex items-center justify-between border-t border-studio-border pt-2 text-amber-300">
              <dt className="font-medium">Needed to start</dt>
              <dd className="font-mono font-semibold">{formatEur(needCents)}</dd>
            </div>
          )}
        </dl>

        <div className="space-y-2">
          <p className="text-xs font-medium text-slate-300">Choose a top-up pack (Stripe Checkout)</p>
          <div className="grid grid-cols-3 gap-2">
            {packs.map((pack) => {
              const tooSmall = short && pack.amount_cents < needCents;
              return (
                <button
                  key={pack.id}
                  type="button"
                  disabled={Boolean(busyKey)}
                  onClick={() => void triggerTopUp(pack.id, { pack_id: pack.id })}
                  className={`flex flex-col items-center rounded-xl border px-3 py-3 text-center transition ${
                    tooSmall
                      ? "border-studio-border/60 bg-studio-bg/50 text-slate-400 hover:border-slate-500"
                      : "border-indigo-500/40 bg-indigo-500/10 text-white hover:border-indigo-400 hover:bg-indigo-500/20"
                  } disabled:opacity-45`}
                >
                  <span className="font-mono text-base font-bold">
                    {busyKey === pack.id ? "..." : `€${Math.round(pack.amount_cents / 100)}`}
                  </span>
                  <span className="mt-0.5 text-[10px] text-slate-400">
                    ~{pack.estimated_minutes} min
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        <div>
          <button
            type="button"
            onClick={() => setCustomOpen((v) => !v)}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-indigo-300 hover:text-indigo-200"
          >
            Custom amount ({formatEur(pricing.min_topup_cents)}–{formatEur(pricing.max_topup_cents)})
            <ChevronDown className={`h-3.5 w-3.5 transition ${customOpen ? "rotate-180" : ""}`} />
          </button>

          {customOpen && (
            <form onSubmit={handleCustomSubmit} className="mt-2.5 flex items-center gap-2">
              <div className="relative flex-1">
                <span className="pointer-events-none absolute left-3 top-2 text-xs text-slate-400">€</span>
                <input
                  type="text"
                  inputMode="numeric"
                  pattern="[0-9]*"
                  placeholder="15"
                  value={amountEur}
                  onChange={(e) => setAmountEur(e.target.value.replace(/\D/g, ""))}
                  className="w-full rounded-lg border border-studio-border bg-studio-bg py-1.5 pl-7 pr-3 font-mono text-sm text-white outline-none focus:border-indigo-500"
                />
              </div>
              <button
                type="submit"
                disabled={Boolean(busyKey) || !customValid}
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-45"
              >
                <CreditCard className="h-3.5 w-3.5" />
                {busyKey === "custom" ? "Opening..." : "Add"}
              </button>
            </form>
          )}
        </div>

        {!stripeEnabled && (
          <p className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-200">
            Stripe Checkout is ready on the backend — run <code>deploy/configure-stripe.py</code>{" "}
            with your Stripe key when you want live card top-ups. Your €5.00 welcome credit works immediately!
          </p>
        )}

        {error && (
          <p className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200" role="alert">
            {error}
          </p>
        )}
      </div>
    </div>
  );
}
