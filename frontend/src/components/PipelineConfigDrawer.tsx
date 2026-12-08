import { useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  FlaskConical,
  ShieldCheck,
  SlidersHorizontal,
} from "lucide-react";
import type {
  ConfigDefaultsResponse,
  PipelineOptions,
  SegmentOverride,
} from "../types";

interface PipelineConfigDrawerProps {
  defaults: ConfigDefaultsResponse | null;
  options: PipelineOptions;
  onChangeOptions: (patch: Partial<PipelineOptions>) => void;
  mockMode: boolean;
}

export function PipelineConfigDrawer({
  defaults,
  options,
  onChangeOptions,
  mockMode,
}: PipelineConfigDrawerProps) {
  const [open, setOpen] = useState(false);
  const [overrideText, setOverrideText] = useState("");
  const [overrideError, setOverrideError] = useState<string | null>(null);

  const handleOverrideChange = (raw: string) => {
    setOverrideText(raw);
    const trimmed = raw.trim();
    if (!trimmed) {
      setOverrideError(null);
      onChangeOptions({ segments_override: null });
      return;
    }
    try {
      const parsed = JSON.parse(trimmed) as SegmentOverride[];
      if (!Array.isArray(parsed)) {
        setOverrideError("segments_override must be a JSON array of {start, end, text}.");
        return;
      }
      setOverrideError(null);
      onChangeOptions({ segments_override: parsed });
    } catch (err) {
      setOverrideError((err as Error).message);
    }
  };

  return (
    <section className="studio-card overflow-hidden">
      <button
        type="button"
        onClick={() => setOpen((prev) => !prev)}
        className="flex w-full items-center justify-between px-5 py-3.5 text-left transition hover:bg-studio-elevated/40"
      >
        <div className="flex items-center gap-2.5">
          <SlidersHorizontal className="h-4 w-4 text-indigo-400" />
          <span className="text-sm font-semibold text-white">Studio Options &amp; Stack</span>
          <span className="hidden rounded-md bg-studio-elevated px-2 py-0.5 font-mono text-[11px] text-slate-400 sm:inline">
            {options.multi_speaker ? "multi-speaker" : "single speaker"} &middot;{" "}
            {options.mix_room_tone ? "BG preserve ON" : "vocals only"} &middot;{" "}
            {options.enable_subtitles
              ? options.burn_subtitles
                ? "subs BURN"
                : "subs mov_text"
              : "subs OFF"}
          </span>
        </div>
        {open ? (
          <ChevronUp className="h-4 w-4 text-slate-400" />
        ) : (
          <ChevronDown className="h-4 w-4 text-slate-400" />
        )}
      </button>

      {open && (
        <div className="border-t border-studio-border px-5 py-4 space-y-4">
          {mockMode && (
            <div className="flex items-start gap-2.5 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-200">
              <FlaskConical className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
              <div>
                <p className="font-semibold text-amber-100">
                  Dry-Run / Mock Pipeline Active (`DUBSYNC_MOCK_PIPELINE=true`)
                </p>
                <p className="mt-0.5 text-amber-200/80">
                  The backend is running in CPU-only verification mode — all 4 stages, SSE updates,
                  background preservation mix, and FFmpeg remux run without requiring a GPU. Set{" "}
                  <code className="font-mono">DUBSYNC_MOCK_PIPELINE=false</code> in{" "}
                  <code className="font-mono">backend/.env</code> for GCP L4 GPU inference.
                </p>
              </div>
            </div>
          )}

          {/* Read-only Single Highest-Quality Commercial-Safe Stack Summary */}
          {defaults?.stack && defaults.stack.length > 0 && (
            <div className="rounded-lg border border-emerald-500/20 bg-emerald-500/5 p-3">
              <div className="mb-2 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-emerald-300">
                <ShieldCheck className="h-3.5 w-3.5" />
                Single Highest-Quality Stack (Apache 2.0 / MIT / Vertex AI &middot; GCP L4 Ready)
              </div>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-4">
                {defaults.stack.map((item, idx) => (
                  <div
                    key={item.stage}
                    className="rounded-md border border-studio-border/80 bg-studio-bg/70 px-2.5 py-2"
                  >
                    <p className="font-mono text-[10px] text-slate-500">
                      Stage {idx + 1} &middot; {item.license}
                    </p>
                    <p className="mt-0.5 text-[11px] font-semibold text-slate-200 leading-tight">
                      {item.name}
                    </p>
                    <p className="mt-0.5 text-[10px] text-slate-400 leading-snug">
                      {item.model}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Subtitles & Background Preservation */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <label className="flex cursor-pointer items-center justify-between rounded-lg border border-studio-border bg-studio-bg px-3.5 py-2.5">
              <div className="pr-3">
                <span className="block text-xs font-medium text-slate-200">
                  Preserve Music + SFX + Ambience
                </span>
                <span className="block text-[10px] text-slate-400">
                  2-pass surgical BG stem (-16 LUFS master)
                </span>
              </div>
              <input
                type="checkbox"
                checked={options.mix_room_tone}
                onChange={(e) => onChangeOptions({ mix_room_tone: e.target.checked })}
                className="h-4 w-4 shrink-0 accent-indigo-500"
              />
            </label>

            <label className="flex cursor-pointer items-center justify-between rounded-lg border border-studio-border bg-studio-bg px-3.5 py-2.5">
              <div className="pr-3">
                <span className="block text-xs font-medium text-slate-200">
                  Subtitles (SRT + VTT, mov_text)
                </span>
                <span className="block text-[10px] text-slate-400">
                  Zero extra GPU cost &middot; speaker-labeled
                </span>
              </div>
              <input
                type="checkbox"
                checked={options.enable_subtitles}
                onChange={(e) => {
                  const enabled = e.target.checked;
                  onChangeOptions({
                    enable_subtitles: enabled,
                    ...(enabled ? {} : { burn_subtitles: false }),
                  });
                }}
                className="h-4 w-4 shrink-0 accent-indigo-500"
              />
            </label>

            <label
              className={`flex items-center justify-between rounded-lg border border-studio-border bg-studio-bg px-3.5 py-2.5 ${
                options.enable_subtitles ? "cursor-pointer" : "cursor-not-allowed opacity-50"
              }`}
            >
              <div className="pr-3">
                <span className="block text-xs font-medium text-slate-200">
                  Burn-in Captions
                </span>
                <span className="block text-[10px] text-slate-400">
                  Hardcode styled target captions into video
                </span>
              </div>
              <input
                type="checkbox"
                disabled={!options.enable_subtitles}
                checked={options.enable_subtitles && options.burn_subtitles}
                onChange={(e) => onChangeOptions({ burn_subtitles: e.target.checked })}
                className="h-4 w-4 shrink-0 accent-indigo-500"
              />
            </label>
          </div>

          {/* Optional human-in-the-loop segments_override */}
          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Optional <code className="font-mono text-indigo-300">segments_override</code> JSON
              (human-in-the-loop edited turns)
            </label>
            <textarea
              rows={2}
              value={overrideText}
              onChange={(e) => handleOverrideChange(e.target.value)}
              placeholder='[{"start": 0.2, "end": 2.4, "text": "Hola a todos, bienvenidos."}]'
              className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2 font-mono text-xs text-slate-200 placeholder:text-slate-600 outline-none focus:border-indigo-500"
            />
            {overrideError && (
              <p className="mt-1 text-xs text-rose-400">{overrideError}</p>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
