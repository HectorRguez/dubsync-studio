import { useState } from "react";
import { ChevronDown, ChevronUp, FlaskConical, SlidersHorizontal } from "lucide-react";
import type {
  ConfigDefaultsResponse,
  PipelineOptions,
  SegmentOverride,
  TranslatorOption,
} from "../types";

const FALLBACK_TRANSLATORS: TranslatorOption[] = [
  {
    id: "local_qwen3_4b",
    label: "Qwen3-4B-Instruct (Apache 2.0, ~8.1GB)",
    model_id: "Qwen/Qwen3-4B-Instruct-2507",
    params: "4B",
    vram_gb: "~8.1 GB FP16",
    license: "Apache 2.0",
    description: "Default commercial-safe small local translator with strong regional dialect control.",
  },
  {
    id: "local_qwen3_1_7b",
    label: "Qwen3-1.7B (Apache 2.0, ~3.5GB)",
    model_id: "Qwen/Qwen3-1.7B",
    params: "1.7B",
    vram_gb: "~3.5 GB FP16",
    license: "Apache 2.0",
    description: "Ultra-lightweight local translator (non-thinking mode for crisp JSON).",
  },
  {
    id: "local_hy_mt_1_8b",
    label: "HY-MT1.5-1.8B (MT Specialist)",
    model_id: "tencent/HY-MT1.5-1.8B",
    params: "1.8B",
    vram_gb: "~3.8 GB FP16",
    license: "Tencent HY Community License",
    description: "Dedicated 1.8B MT specialist (Tencent HY Community License).",
  },
  {
    id: "openai_compatible",
    label: "OpenAI-Compatible API",
    model_id: null,
    params: "Remote / Custom",
    vram_gb: "0 GB local",
    license: "External API",
    description: "External OpenAI-compatible HTTP endpoint configured in backend/.env.",
  },
  {
    id: "segments_override",
    label: "Manual JSON Override",
    model_id: null,
    params: "Deterministic",
    vram_gb: "0 GB local",
    license: "MIT",
    description: "Bypass LLM translation using segments_override JSON.",
  },
];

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

  const translators =
    defaults?.translators && defaults.translators.length > 0
      ? defaults.translators
      : FALLBACK_TRANSLATORS;
  const activeTranslator = translators.find((t) => t.id === options.translator);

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
            {options.translator} &middot; {options.inference_steps} steps &middot;{" "}
            {options.enable_subtitles
              ? options.burn_subtitles
                ? "subs BURN"
                : "subs ON"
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
              {options.voice_strategy === "bootstrap_seedvc_qwen3_icl" && (
                <p className="mt-1 text-[10px] text-amber-300">
                  Optional GPL-3.0 Seed-VC runs in an isolated subprocess venv. Default uses MIT ChatterboxVC.
                </p>
              )}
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
                Stage 3 &middot; Translator Model
              </label>
              <select
                value={options.translator}
                onChange={(e) =>
                  onChangeOptions({
                    translator: e.target.value as PipelineOptions["translator"],
                  })
                }
                className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-xs text-slate-100 outline-none focus:border-indigo-500"
              >
                {translators.map((t) => (
                  <option key={t.id} value={t.id}>
                    {t.label}
                  </option>
                ))}
              </select>
              {activeTranslator && (
                <p
                  className={`mt-1 text-[10px] ${
                    activeTranslator.id === "local_hy_mt_1_8b"
                      ? "text-amber-300"
                      : "text-slate-400"
                  }`}
                >
                  {activeTranslator.params} &middot; {activeTranslator.vram_gb} &middot;{" "}
                  {activeTranslator.license}
                </p>
              )}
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
            <div className="flex items-start sm:pt-5">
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

          {/* Zero-Cost Subtitles & Burn-In Toggles */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <label className="flex cursor-pointer items-center justify-between rounded-lg border border-studio-border bg-studio-bg px-3.5 py-2.5">
              <div className="pr-3">
                <span className="block text-xs font-medium text-slate-200">
                  Generate Subtitles (SRT + VTT, zero extra GPU cost)
                </span>
                <span className="block text-[10px] text-slate-400">
                  Exports synced source &amp; target .srt/.vtt + soft-muxes MP4 mov_text track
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
                  Hardcode styled target subtitles into video frames (re-encodes video)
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

          {/* Dialect Anchor Path & Multi-Speaker Scaffold */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Optional 5s Native Dialect Anchor Path
              </label>
              <input
                type="text"
                value={options.dialect_anchor_path ?? ""}
                onChange={(e) =>
                  onChangeOptions({
                    dialect_anchor_path: e.target.value.trim() ? e.target.value : null,
                  })
                }
                placeholder="/path/to/native_5s_anchor.wav (replaces VoiceDesign)"
                className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2 font-mono text-xs text-slate-200 placeholder:text-slate-600 outline-none focus:border-indigo-500"
              />
            </div>

            <div className="flex items-start sm:pt-5">
              <label className="flex w-full cursor-pointer items-center justify-between rounded-lg border border-studio-border bg-studio-bg px-3.5 py-2">
                <div className="pr-3">
                  <span className="block text-xs font-medium text-slate-200">
                    Multi-Speaker Mode
                  </span>
                  <span className="block text-[10px] text-slate-400">
                    Diarization (pyannote-3.1) + per-speaker solo ref &amp; ASD face routing
                  </span>
                </div>
                <input
                  type="checkbox"
                  checked={options.multi_speaker}
                  onChange={(e) => onChangeOptions({ multi_speaker: e.target.checked })}
                  className="h-4 w-4 shrink-0 accent-indigo-500"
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
