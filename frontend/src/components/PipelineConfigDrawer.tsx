import { useState } from "react";
import { ChevronDown, ChevronUp, FlaskConical, SlidersHorizontal } from "lucide-react";
import type { ConfigDefaultsResponse, PipelineOptions, SegmentOverride } from "../types";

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
          <span className="text-sm font-semibold text-white">Pipeline Configuration</span>
          <span className="hidden rounded-md bg-studio-elevated px-2 py-0.5 font-mono text-[11px] text-slate-400 sm:inline">
            {options.stem_model} &middot; {options.inference_steps} steps &middot;{" "}
            {options.mix_room_tone ? "room-tone ON" : "room-tone OFF"}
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
                  The backend is running in CPU-only verification mode — all 5 stages, SSE updates,
                  room-tone mixing, and FFmpeg remux run without requiring GPU venvs. Set{" "}
                  <code className="font-mono">DUBSYNC_MOCK_PIPELINE=false</code> in{" "}
                  <code className="font-mono">backend/.env</code> for GPU inference.
                </p>
              </div>
            </div>
          )}

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {/* Stage 1: Stem Separator */}
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Stage 1 &middot; Stem Separator
              </label>
              <select
                value={options.stem_model}
                onChange={(e) =>
                  onChangeOptions({
                    stem_model: e.target.value as PipelineOptions["stem_model"],
                  })
                }
                className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-xs text-slate-100 outline-none focus:border-indigo-500"
              >
                {(defaults?.stem_models ?? []).map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label} [{m.license}]
                  </option>
                ))}
              </select>
            </div>

            {/* Stage 2: ASR */}
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Stage 2 &middot; ASR &amp; Forced Alignment
              </label>
              <select
                value={options.asr_engine}
                onChange={(e) =>
                  onChangeOptions({
                    asr_engine: e.target.value as PipelineOptions["asr_engine"],
                  })
                }
                className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-xs text-slate-100 outline-none focus:border-indigo-500"
              >
                {(defaults?.asr_engines ?? []).map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label} [{m.license}]
                  </option>
                ))}
              </select>
            </div>

            {/* Stage 4: Voice Strategy */}
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Stage 4 &middot; Voice Strategy
              </label>
              <select
                value={options.voice_strategy}
                onChange={(e) =>
                  onChangeOptions({
                    voice_strategy: e.target.value as PipelineOptions["voice_strategy"],
                  })
                }
                className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-xs text-slate-100 outline-none focus:border-indigo-500"
              >
                {(defaults?.voice_strategies ?? []).map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label} [{m.license}]
                  </option>
                ))}
              </select>
            </div>

            {/* Stage 5: Lip-Sync Engine */}
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Stage 5 &middot; Lip-Sync Engine
              </label>
              <select
                value={options.lipsync_engine}
                onChange={(e) =>
                  onChangeOptions({
                    lipsync_engine: e.target.value as PipelineOptions["lipsync_engine"],
                  })
                }
                className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-xs text-slate-100 outline-none focus:border-indigo-500"
              >
                {(defaults?.lipsync_engines ?? []).map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label} [{m.license}]
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            {/* Diffusion Steps */}
            <div>
              <div className="mb-1.5 flex items-center justify-between text-xs">
                <span className="font-medium text-slate-300">Diffusion Steps</span>
                <span className="font-mono text-indigo-300">{options.inference_steps}</span>
              </div>
              <input
                type="range"
                min={5}
                max={40}
                step={1}
                value={options.inference_steps}
                onChange={(e) => onChangeOptions({ inference_steps: Number(e.target.value) })}
                className="w-full accent-indigo-500"
              />
            </div>

            {/* Guidance Scale */}
            <div>
              <div className="mb-1.5 flex items-center justify-between text-xs">
                <span className="font-medium text-slate-300">Guidance Scale</span>
                <span className="font-mono text-indigo-300">
                  {options.guidance_scale.toFixed(1)}
                </span>
              </div>
              <input
                type="range"
                min={1.0}
                max={3.5}
                step={0.1}
                value={options.guidance_scale}
                onChange={(e) => onChangeOptions({ guidance_scale: Number(e.target.value) })}
                className="w-full accent-indigo-500"
              />
            </div>

            {/* Pause Split Gap */}
            <div>
              <div className="mb-1.5 flex items-center justify-between text-xs">
                <span className="font-medium text-slate-300">Pause Split Gap</span>
                <span className="font-mono text-indigo-300">
                  {options.pause_threshold_s.toFixed(2)}s
                </span>
              </div>
              <input
                type="range"
                min={0.2}
                max={0.8}
                step={0.05}
                value={options.pause_threshold_s}
                onChange={(e) => onChangeOptions({ pause_threshold_s: Number(e.target.value) })}
                className="w-full accent-indigo-500"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Translator Backend
              </label>
              <select
                value={options.translation_provider}
                onChange={(e) =>
                  onChangeOptions({
                    translation_provider: e.target
                      .value as PipelineOptions["translation_provider"],
                  })
                }
                className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-xs text-slate-100 outline-none focus:border-indigo-500"
              >
                <option value="openai_compatible">OpenAI-Compatible API (backend/.env)</option>
                <option value="local_qwen25">Local Qwen2.5-7B-Instruct</option>
                <option value="override_only">Manual JSON Override Only</option>
              </select>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Face Super-Resolution Hook
              </label>
              <select
                value={options.face_sr}
                onChange={(e) =>
                  onChangeOptions({
                    face_sr: e.target.value as PipelineOptions["face_sr"],
                  })
                }
                className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-xs text-slate-100 outline-none focus:border-indigo-500"
              >
                {(defaults?.face_sr_options ?? []).map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>

            {/* Room Tone Mix Toggle */}
            <div className="flex items-end">
              <label className="flex w-full cursor-pointer items-center justify-between rounded-lg border border-studio-border bg-studio-bg px-3 py-2">
                <div>
                  <span className="block text-xs font-medium text-slate-200">
                    Mix Room-Tone Stem
                  </span>
                  <span className="block text-[10px] text-slate-500">
                    Prevents digital zero pauses
                  </span>
                </div>
                <input
                  type="checkbox"
                  checked={options.mix_room_tone}
                  onChange={(e) => onChangeOptions({ mix_room_tone: e.target.checked })}
                  className="h-4 w-4 accent-indigo-500"
                />
              </label>
            </div>
          </div>

          {/* Optional deterministic segments_override */}
          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Optional <code className="font-mono text-indigo-300">segments_override</code> JSON
              (deterministic script reproduction)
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
