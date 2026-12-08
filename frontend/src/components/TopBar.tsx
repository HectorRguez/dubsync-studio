import {
  Activity,
  Cloud,
  Cpu,
  FlaskConical,
  LogOut,
  Plus,
  Radio,
  RefreshCw,
  Wallet,
} from "lucide-react";
import { formatEur } from "../api";
import type { HealthResponse } from "../types";

interface TopBarProps {
  health: HealthResponse | null;
  backendError: string | null;
  userEmail?: string | null;
  balanceCents?: number | null;
  billingEnabled?: boolean;
  onOpenBalance?: () => void;
  onRefresh: () => void;
  onSignOut?: () => void;
}

export function TopBar({
  health,
  backendError,
  userEmail,
  balanceCents,
  billingEnabled = false,
  onOpenBalance,
  onRefresh,
  onSignOut,
}: TopBarProps) {
  const isGcp = health?.storage_backend === "gcp";

  return (
    <header className="sticky top-0 z-30 border-b border-studio-border bg-studio-bg/90 backdrop-blur-md">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-indigo-500 to-violet-600 shadow-lg shadow-indigo-500/25">
            <Radio className="h-5 w-5 text-white" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-base font-semibold tracking-tight text-white">
                DubSync Studio
              </h1>
              <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-medium uppercase tracking-wider text-emerald-300">
                C++20 / L4 Serverless
              </span>
            </div>
            <p className="text-xs text-slate-400">
              RoFormer C++20 &middot; Gemini 4 Hydrogen &middot; Gemini 3.8 TTS &middot; TBDub V1.1 GGML CUDA
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {backendError ? (
            <div className="flex items-center gap-1.5 rounded-full border border-rose-500/40 bg-rose-500/10 px-3 py-1 text-xs font-medium text-rose-300">
              <span className="h-2 w-2 rounded-full bg-rose-500" />
              Backend Offline
            </div>
          ) : health ? (
            <>
              <div className="flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-300">
                <span className="h-2 w-2 animate-pulse rounded-full bg-emerald-400" />
                API Online
              </div>

              <div className="flex items-center gap-1.5 rounded-full border border-indigo-500/40 bg-indigo-500/10 px-3 py-1 text-xs font-medium text-indigo-200">
                {isGcp ? <Cloud className="h-3.5 w-3.5" /> : <Cpu className="h-3.5 w-3.5" />}
                <span>
                  {isGcp
                    ? "GCP Cloud Run L4 (Scale-to-Zero)"
                    : health.cuda_available
                      ? health.gpu_name || "Local CUDA GPU"
                      : "Local CPU"}
                </span>
              </div>

              {health.mock_pipeline && (
                <div className="flex items-center gap-1.5 rounded-full border border-amber-500/40 bg-amber-500/10 px-3 py-1 text-xs font-medium text-amber-300">
                  <FlaskConical className="h-3.5 w-3.5" />
                  Mock Mode
                </div>
              )}
            </>
          ) : (
            <div className="flex items-center gap-1.5 rounded-full border border-studio-border bg-studio-elevated px-3 py-1 text-xs text-slate-400">
              <Activity className="h-3.5 w-3.5 animate-spin" />
              Connecting...
            </div>
          )}

          {billingEnabled && balanceCents != null && onOpenBalance && (
            <button
              type="button"
              onClick={onOpenBalance}
              className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/40 bg-emerald-500/10 px-3 py-1 text-xs font-semibold text-emerald-200 transition hover:border-emerald-400 hover:bg-emerald-500/20"
              title="Prepaid studio balance — click to top up"
            >
              <Wallet className="h-3.5 w-3.5 text-emerald-400" />
              <span className="font-mono">{formatEur(balanceCents)}</span>
              <span className="inline-flex items-center gap-0.5 rounded-full bg-emerald-500/20 px-1.5 py-0.5 text-[10px] font-medium text-emerald-200">
                <Plus className="h-2.5 w-2.5" />
                Top Up
              </span>
            </button>
          )}

          {userEmail && onSignOut && (
            <button
              type="button"
              onClick={onSignOut}
              className="inline-flex items-center gap-1.5 rounded-lg border border-studio-border bg-studio-elevated px-2.5 py-1.5 text-xs text-slate-300 transition hover:border-rose-500/40 hover:text-white"
              title={`Signed in as ${userEmail} — Click to sign out`}
            >
              <span className="hidden max-w-[140px] truncate sm:inline">{userEmail}</span>
              <LogOut className="h-3.5 w-3.5" />
            </button>
          )}

          <button
            type="button"
            onClick={onRefresh}
            className="rounded-lg border border-studio-border bg-studio-elevated p-1.5 text-slate-400 transition hover:border-slate-600 hover:text-white"
            title="Refresh jobs & status"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </header>
  );
}
