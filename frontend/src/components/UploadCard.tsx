import { useRef, useState } from "react";
import { Film, Globe2, Sparkles, UploadCloud, Users, X } from "lucide-react";
import type { LanguageOption, PipelineOptions } from "../types";

interface UploadCardProps {
  languages: LanguageOption[];
  options: PipelineOptions;
  onChangeOptions: (patch: Partial<PipelineOptions>) => void;
  selectedFile: File | null;
  onSelectFile: (file: File | null) => void;
  submitting: boolean;
  onSubmit: () => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function UploadCard({
  languages,
  options,
  onChangeOptions,
  selectedFile,
  onSelectFile,
  submitting,
  onSubmit,
}: UploadCardProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);

  const targetLangObj =
    languages.find((l) => l.code === options.target_lang) ?? languages[0];
  const accents = targetLangObj?.accents ?? [options.accent];

  const handleTargetLangChange = (code: string) => {
    const nextLang = languages.find((l) => l.code === code);
    const nextAccent = nextLang?.accents[0] ?? options.accent;
    onChangeOptions({ target_lang: code, accent: nextAccent });
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    const dropped = e.dataTransfer.files?.[0];
    if (dropped) onSelectFile(dropped);
  };

  return (
    <section className="studio-card p-5">
      <div className="mb-4 flex items-center justify-between">
        <div>
          <h2 className="text-sm font-semibold text-white">New Dubbing Job</h2>
          <p className="text-xs text-slate-400">
            Upload a clip, choose target language &amp; regional accent, then run the commercial-safe 5-stage stack.
          </p>
        </div>
      </div>

      {/* Drag & Drop Zone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        onClick={() => inputRef.current?.click()}
        className={`group relative flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-8 text-center transition ${
          dragging
            ? "border-indigo-400 bg-indigo-500/10"
            : selectedFile
              ? "border-emerald-500/40 bg-emerald-500/5"
              : "border-studio-border bg-studio-bg/60 hover:border-indigo-500/50 hover:bg-studio-elevated/40"
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept="video/mp4,video/quicktime,video/x-matroska,video/webm,.mp4,.mov,.mkv,.webm"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) onSelectFile(f);
          }}
        />

        {selectedFile ? (
          <div className="flex w-full max-w-md items-center justify-between gap-3 rounded-lg border border-emerald-500/30 bg-studio-surface px-4 py-3">
            <div className="flex min-w-0 items-center gap-3 text-left">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-emerald-500/15 text-emerald-300">
                <Film className="h-5 w-5" />
              </div>
              <div className="min-w-0">
                <p className="truncate text-sm font-medium text-white">
                  {selectedFile.name}
                </p>
                <p className="text-xs text-slate-400">
                  {formatBytes(selectedFile.size)} &middot; Click to replace
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                onSelectFile(null);
              }}
              className="rounded-md p-1 text-slate-400 hover:bg-studio-elevated hover:text-white"
              title="Remove file"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        ) : (
          <>
            <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-xl bg-studio-elevated text-indigo-400 transition group-hover:scale-105 group-hover:text-indigo-300">
              <UploadCloud className="h-6 w-6" />
            </div>
            <p className="text-sm font-medium text-slate-200">
              Drop a video here or <span className="text-indigo-400">browse files</span>
            </p>
            <p className="mt-1 text-xs text-slate-500">
              MP4, MOV, MKV, or WebM &middot; Preserves BS-RoFormer Music+SFX &amp; 44.1 kHz stereo audio
            </p>
          </>
        )}
      </div>

      {/* Language & Accent Selectors */}
      <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div>
          <label className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-slate-300">
            <Globe2 className="h-3.5 w-3.5 text-slate-400" />
            Source Language
          </label>
          <select
            value={options.source_lang}
            onChange={(e) => onChangeOptions({ source_lang: e.target.value })}
            className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-sm text-slate-100 outline-none focus:border-indigo-500"
          >
            {languages.map((lang) => (
              <option key={lang.code} value={lang.code}>
                {lang.label} ({lang.code.toUpperCase()})
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-slate-300">
            <Globe2 className="h-3.5 w-3.5 text-indigo-400" />
            Target Language
          </label>
          <select
            value={options.target_lang}
            onChange={(e) => handleTargetLangChange(e.target.value)}
            className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-sm text-slate-100 outline-none focus:border-indigo-500"
          >
            {languages.map((lang) => (
              <option key={lang.code} value={lang.code}>
                {lang.label} ({lang.code.toUpperCase()})
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-slate-300">
            <Sparkles className="h-3.5 w-3.5 text-violet-400" />
            Native Accent / Region
          </label>
          <select
            value={options.accent}
            onChange={(e) => onChangeOptions({ accent: e.target.value })}
            className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-sm text-slate-100 outline-none focus:border-indigo-500"
          >
            {accents.map((acc) => (
              <option key={acc} value={acc}>
                {acc}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Accent Guidance & Multi-Speaker Podcast Mode */}
      <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-12">
        <div className="md:col-span-8">
          <label className="mb-1.5 flex items-center justify-between text-xs font-medium text-slate-300">
            <span>Accent &amp; Delivery Guidance (Optional)</span>
            <span className="text-[10px] font-normal text-slate-500">
              Guides Gemma 4 Director &amp; VoiceDesign
            </span>
          </label>
          <input
            type="text"
            value={options.accent_style_prompt}
            onChange={(e) => onChangeOptions({ accent_style_prompt: e.target.value })}
            placeholder="e.g. Warm Madrid broadcaster, natural Castilian idioms, relaxed conversational pace"
            className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-xs text-slate-100 placeholder:text-slate-600 outline-none focus:border-indigo-500"
          />
        </div>

        <div className="flex items-end md:col-span-4">
          <label className="flex w-full cursor-pointer items-center justify-between rounded-lg border border-studio-border bg-studio-bg px-3 py-2 transition hover:border-indigo-500/40">
            <div className="flex items-center gap-2 pr-2">
              <Users className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
              <div>
                <span className="block text-xs font-medium text-slate-200">
                  Multi-Speaker Podcast
                </span>
                <span className="block text-[10px] text-slate-500">
                  2-pass [LEFT] &rarr; [RIGHT] sync
                </span>
              </div>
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

      {/* Action Button */}
      <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
        <p className="font-mono text-[11px] text-slate-500">
          BS-RoFormer &middot; Qwen3-ASR &middot; Gemma 4 E4B &middot; ChatterboxVC+Qwen3-TTS &middot; LatentSync 512px (MediaPipe)
        </p>
        <button
          type="button"
          disabled={!selectedFile || submitting}
          onClick={onSubmit}
          className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-600/25 transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-45"
        >
          <Sparkles className="h-4 w-4" />
          {submitting ? "Uploading & Starting..." : "Start Dubbing Job"}
        </button>
      </div>
    </section>
  );
}
