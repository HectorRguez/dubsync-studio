import { Activity, Cpu, FlaskConical, Radio, RefreshCw, ShieldCheck } from "lucide-react";
import type { HealthResponse } from "../types";

interface TopBarProps {
  health: HealthResponse | null;
  backendError: string | null;
  onRefresh: () => void;
}

export function TopBar({ health, backendError, onRefresh }: TopBarProps) {
  const readyVenvs = health
    ? Object.values(health.venvs).filter(Boolean).length
    : 0;
  const totalVenvs = health ? Object.keys(health.venvs).length : 6;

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
                100% Commercial-Safe
              </span>
            </div>
            <p className="text-xs text-slate-400">
              Gemma 4 Multimodal Director &middot; Zero-Accent Dubbing &middot; 512&times;512 Lip-Sync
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

              <div
                className={`flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium ${
                  health.cuda_available
                    ? "border-indigo-500/40 bg-indigo-500/10 text-indigo-200"
                    : "border-slate-700 bg-studio-elevated text-slate-300"
                }`}
                title={
                  health.cuda_available
                    ? `CUDA GPU detected: ${health.gpu_name ?? "NVIDIA GPU"}`
                    : "No CUDA GPU detected"
                }
              >
                <Cpu className="h-3.5 w-3.5" />
                <span>
                  {health.cuda_available
                    ? health.gpu_name || "CUDA GPU"
                    : "CPU Mode"}
                </span>
              </div>

              <div
                className="hidden items-center gap-1.5 rounded-full border border-studio-border bg-studio-elevated px-3 py-1 text-xs text-slate-300 md:flex"
                title={Object.entries(health.venvs)
                  .map(([k, ok]) => `${k}: ${ok ? "ready" : "missing"}`)
                  .join(" | ")}
              >
                <ShieldCheck className="h-3.5 w-3.5 text-slate-400" />
                <span>
                  Venvs {readyVenvs}/{totalVenvs}
                </span>
              </div>

              {health.mock_pipeline && (
                <div className="flex items-center gap-1.5 rounded-full border border-amber-500/40 bg-amber-500/10 px-3 py-1 text-xs font-medium text-amber-300">
                  <FlaskConical className="h-3.5 w-3.5" />
                  Mock Pipeline
                </div>
              )}
            </>
          ) : (
            <div className="flex items-center gap-1.5 rounded-full border border-studio-border bg-studio-elevated px-3 py-1 text-xs text-slate-400">
              <Activity className="h-3.5 w-3.5 animate-spin" />
              Connecting...
            </div>
          )}

          <button
            type="button"
            onClick={onRefresh}
            className="rounded-lg border border-studio-border bg-studio-elevated p-1.5 text-slate-400 transition hover:border-slate-600 hover:text-white"
            title="Refresh backend status"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </header>
  );
}
