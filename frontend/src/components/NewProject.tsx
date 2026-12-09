import { useEffect, useMemo, useRef, useState, type DragEvent } from "react";
import { ArrowRight, ChevronDown, Film, Upload } from "lucide-react";
import { formatEur } from "../api";
import { billedMinutesFor, formatBytes, formatClock } from "../lib/format";
import type { LanguageOption, PipelineOptions, PricingModelInfo, SegmentOverride } from "../types";
import { Spinner, SwitchRow } from "./ui/bits";

interface NewProjectProps {
  languages: LanguageOption[];
  options: PipelineOptions;
  onChangeOptions: (patch: Partial<PipelineOptions>) => void;
  selectedFile: File | null;
  selectedDuration: number | null;
  onSelectFile: (file: File | null, durationSeconds: number | null) => void;
  billingEnabled: boolean;
  balanceCents: number;
  pricing: PricingModelInfo;
  submitting: boolean;
  uploadProgress: number | null;
  /** `payUpToCents` set: pay this fee from the balance as soon as the upload is in. */
  onSubmit: (payUpToCents: number | null) => void;
  onOpenTopUp: (needCents: number) => void;
}

const LOUDNESS = [
  { value: -16, label: "Online video" },
  { value: -14, label: "Social, a little louder" },
  { value: -23, label: "Broadcast TV, quieter" },
];

const ACCEPT = "video/mp4,video/quicktime,video/x-matroska,video/webm,.mp4,.mov,.mkv,.webm";

export function NewProject({
  languages,
  options,
  onChangeOptions,
  selectedFile,
  selectedDuration,
  onSelectFile,
  billingEnabled,
  balanceCents,
  pricing,
  submitting,
  uploadProgress,
  onSubmit,
  onOpenTopUp,
}: NewProjectProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [overrideText, setOverrideText] = useState("");
  const [overrideError, setOverrideError] = useState<string | null>(null);
  const [unreadable, setUnreadable] = useState(false);

  // One object URL per chosen file: it feeds the preview frame and the length reading.
  const previewUrl = useMemo(
    () => (selectedFile ? URL.createObjectURL(selectedFile) : null),
    [selectedFile],
  );
  useEffect(() => {
    setUnreadable(false);
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  useEffect(() => {
    if (!selectedFile && inputRef.current) inputRef.current.value = "";
  }, [selectedFile]);

  const targetLang = languages.find((l) => l.code === options.target_lang) ?? languages[0];
  const accents = targetLang?.accents?.length ? targetLang.accents : [options.accent];

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    const dropped = e.dataTransfer.files?.[0];
    if (dropped) onSelectFile(dropped, null);
  };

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
        setOverrideError("This needs to be a list of lines, each with a start, an end and text.");
        return;
      }
      setOverrideError(null);
      onChangeOptions({ segments_override: parsed });
    } catch {
      setOverrideError("This isn't valid JSON yet.");
    }
  };

  const guided = options.stop_after_stage === "director";
  const billedMin = billedMinutesFor(selectedDuration, pricing);
  const feeCents = billedMin * pricing.price_per_minute_cents;
  const shortCents = Math.max(0, feeCents - balanceCents);
  const uploading = submitting && uploadProgress != null && uploadProgress < 100;

  // With the length known and the balance covering it, one press uploads, pays and starts.
  const payOnSubmit = billingEnabled && selectedDuration != null && shortCents === 0;

  const submitLabel = submitting
    ? uploading
      ? `Uploading ${uploadProgress}%`
      : payOnSubmit
        ? "Starting the dub"
        : "Creating the project"
    : billingEnabled
      ? payOnSubmit
        ? `Upload and start for ${formatEur(feeCents)}`
        : "Upload and continue to payment"
      : guided
        ? "Upload and prepare voice and script"
        : "Upload and start dubbing";

  return (
    <div className="mx-auto max-w-[760px]">
      <h1 className="display text-[32px] sm:text-[44px]">Dub a video</h1>
      <p className="mt-3 max-w-[52ch] text-[16.5px] text-muted">
        Upload a clip and choose a language.{" "}
        {guided
          ? "You'll hear the voice and read the script before anything is rendered."
          : "It will be dubbed straight through, without stopping for review."}
      </p>

      {/* The video */}
      <section className="mt-9" aria-label="Video">
        <input
          ref={inputRef}
          type="file"
          aria-label="Upload video file"
          accept={ACCEPT}
          className="sr-only"
          tabIndex={-1}
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) onSelectFile(f, null);
          }}
        />

        {selectedFile && previewUrl ? (
          <div className="card overflow-hidden">
            <div className="flex flex-col sm:flex-row">
              <div className="relative bg-screen sm:w-[280px] sm:shrink-0">
                <video
                  key={previewUrl}
                  src={`${previewUrl}#t=0.1`}
                  muted
                  playsInline
                  preload="metadata"
                  className="aspect-video h-full w-full object-contain"
                  onLoadedMetadata={(e) => {
                    const d = e.currentTarget.duration;
                    onSelectFile(selectedFile, Number.isFinite(d) && d > 0 ? d : null);
                  }}
                  onError={() => setUnreadable(true)}
                />
                {unreadable && (
                  <span className="absolute inset-0 grid place-items-center text-screen-muted">
                    <Film size={28} aria-hidden="true" />
                  </span>
                )}
                {selectedDuration != null && (
                  <span className="figure absolute bottom-2 right-2 rounded bg-black/75 px-1.5 py-0.5 text-[12px] text-white">
                    {formatClock(selectedDuration)}
                  </span>
                )}
              </div>
              <div className="flex min-w-0 flex-1 flex-col justify-between gap-4 p-5">
                <div className="min-w-0">
                  <p className="truncate text-[16px] font-semibold" title={selectedFile.name}>
                    {selectedFile.name}
                  </p>
                  <p className="mt-0.5 text-[13.5px] text-muted">
                    {formatBytes(selectedFile.size)}
                    {selectedDuration != null
                      ? `, ${formatClock(selectedDuration)} long`
                      : unreadable
                        ? ". The length is measured after upload."
                        : ", reading the length"}
                  </p>
                </div>
                <div className="flex gap-2">
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={submitting}
                    onClick={() => inputRef.current?.click()}
                  >
                    Choose another
                  </button>
                  <button
                    type="button"
                    className="btn btn-quiet btn-sm"
                    disabled={submitting}
                    onClick={() => onSelectFile(null, null)}
                  >
                    Remove
                  </button>
                </div>
              </div>
            </div>

            {billingEnabled && (
              <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1 border-t border-line bg-canvas px-5 py-3.5">
                <p className="figure text-[14px]">
                  {billedMin} min <span className="text-muted">×</span>{" "}
                  {formatEur(pricing.price_per_minute_cents)}/min <span className="text-muted">=</span>{" "}
                  <strong className="text-[16px] font-medium">{formatEur(feeCents)}</strong>
                </p>
                <p className="text-[13.5px] text-muted">
                  {shortCents === 0 ? (
                    <>
                      Covered by your <span className="figure text-fg">{formatEur(balanceCents)}</span>{" "}
                      balance
                    </>
                  ) : (
                    <>
                      Your balance is <span className="figure text-fg">{formatEur(shortCents)}</span> short.{" "}
                      <button type="button" className="link" onClick={() => onOpenTopUp(shortCents)}>
                        Top up
                      </button>
                    </>
                  )}
                </p>
              </div>
            )}
          </div>
        ) : (
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={handleDrop}
            onClick={() => inputRef.current?.click()}
            className={`flex cursor-pointer flex-col items-center rounded-card border-2 border-dashed px-6 py-14 text-center transition-colors sm:py-[72px] ${
              dragging ? "border-accent-bright bg-accent-soft" : "border-line-strong bg-surface hover:border-accent-bright"
            }`}
          >
            <span className="grid h-14 w-14 place-items-center rounded-full bg-tint text-fg">
              {dragging ? <Film size={24} aria-hidden="true" /> : <Upload size={24} aria-hidden="true" />}
            </span>
            <p className="display mt-5 text-[21px]">
              {dragging ? "Let go to add it" : "Drop a video here"}
            </p>
            <p className="mt-1.5 text-[14.5px] text-muted">MP4, MOV, MKV or WebM</p>
            <button
              type="button"
              className="btn btn-secondary mt-6"
              onClick={(e) => {
                e.stopPropagation();
                inputRef.current?.click();
              }}
            >
              Choose a file
            </button>
            {billingEnabled && (
              <p className="mt-6 text-[13.5px] text-muted">
                <span className="figure text-fg">{formatEur(pricing.price_per_minute_cents)}</span> per started
                minute. You see the exact fee before you pay.
              </p>
            )}
          </div>
        )}
      </section>

      {/* Languages */}
      <section className="mt-9" aria-label="Language">
        <div className="grid grid-cols-1 items-end gap-3 sm:grid-cols-[1fr_auto_1fr_1.25fr]">
          <div>
            <label htmlFor="np-source" className="field-label">
              Spoken in
            </label>
            <select
              id="np-source"
              className="select"
              value={options.source_lang}
              onChange={(e) => onChangeOptions({ source_lang: e.target.value })}
            >
              {languages.map((lang) => (
                <option key={lang.code} value={lang.code}>
                  {lang.label}
                </option>
              ))}
            </select>
          </div>
          <ArrowRight size={18} className="mb-[13px] hidden text-muted sm:block" aria-hidden="true" />
          <div>
            <label htmlFor="np-target" className="field-label">
              Dub into
            </label>
            <select
              id="np-target"
              className="select"
              value={options.target_lang}
              onChange={(e) => {
                const next = languages.find((l) => l.code === e.target.value);
                onChangeOptions({
                  target_lang: e.target.value,
                  accent: next?.accents[0] ?? options.accent,
                });
              }}
            >
              {languages.map((lang) => (
                <option key={lang.code} value={lang.code}>
                  {lang.label}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label htmlFor="np-accent" className="field-label">
              Accent
            </label>
            <select
              id="np-accent"
              className="select"
              value={options.accent}
              onChange={(e) => onChangeOptions({ accent: e.target.value })}
            >
              {accents.map((acc) => (
                <option key={acc} value={acc}>
                  {acc}
                </option>
              ))}
            </select>
          </div>
        </div>
      </section>

      {/* Voice direction */}
      <section className="mt-7" aria-label="Voice">
        <label htmlFor="np-direction" className="field-label">
          Accent and voice instructions
        </label>
        <textarea
          id="np-direction"
          rows={3}
          className="textarea"
          value={options.accent_style_prompt}
          onChange={(e) => onChangeOptions({ accent_style_prompt: e.target.value })}
          placeholder="Warm Madrid broadcaster, natural Castilian idioms, relaxed conversational pace"
        />
        <p className="field-hint">
          Optional. Describe how the dubbed voice should sound. You can refine it when you hear the sample.
        </p>
      </section>

      {/* Advanced */}
      <section className="mt-7 border-y border-line">
        <button
          type="button"
          className="flex min-h-[52px] w-full items-center justify-between text-left text-[14.5px] font-semibold"
          aria-expanded={advancedOpen}
          aria-controls="np-advanced"
          onClick={() => setAdvancedOpen((v) => !v)}
        >
          Advanced settings
          <ChevronDown
            size={18}
            aria-hidden="true"
            className={`text-muted transition-transform ${advancedOpen ? "rotate-180" : ""}`}
          />
        </button>
        <div id="np-advanced" hidden={!advancedOpen} className="divide-y divide-line border-t border-line">
          <SwitchRow
            label="More than one person speaks"
            hint="Gives each speaker their own voice and follows who is talking on screen."
            checked={options.multi_speaker}
            onChange={(v) => onChangeOptions({ multi_speaker: v })}
          />
          <SwitchRow
            label="Keep music and background sound"
            hint="Mixes the original ambience back under the new voice."
            checked={options.mix_room_tone}
            onChange={(v) => onChangeOptions({ mix_room_tone: v })}
          />
          <div className="flex flex-col gap-2 py-3.5 sm:flex-row sm:items-center sm:justify-between sm:gap-5">
            <label htmlFor="np-loudness" className="min-w-0">
              <span className="block text-[14.5px] font-semibold">Loudness</span>
              <span className="mt-0.5 block text-[13.5px] text-muted">
                How loud the finished mix is mastered.
              </span>
            </label>
            <select
              id="np-loudness"
              className="select sm:w-[280px]"
              value={options.target_lufs}
              onChange={(e) => onChangeOptions({ target_lufs: Number(e.target.value) })}
            >
              {LOUDNESS.map((l) => (
                <option key={l.value} value={l.value}>
                  {l.label} ({l.value} LUFS)
                </option>
              ))}
              {!LOUDNESS.some((l) => l.value === options.target_lufs) && (
                <option value={options.target_lufs}>Custom ({options.target_lufs} LUFS)</option>
              )}
            </select>
          </div>
          <SwitchRow
            label="Create subtitles"
            hint="Adds a caption track to the video, plus .srt and .vtt files to download."
            checked={options.enable_subtitles}
            onChange={(v) =>
              onChangeOptions({ enable_subtitles: v, ...(v ? {} : { burn_subtitles: false }) })
            }
          />
          <SwitchRow
            label="Burn subtitles into the picture"
            hint="Draws the captions permanently on the video, so they show everywhere."
            checked={options.enable_subtitles && options.burn_subtitles}
            disabled={!options.enable_subtitles}
            onChange={(v) => onChangeOptions({ burn_subtitles: v })}
          />
          <SwitchRow
            label="Dub straight through"
            hint="Skips the voice and script checks and renders everything in one go."
            checked={!guided}
            onChange={(v) => onChangeOptions({ stop_after_stage: v ? null : "director" })}
          />
          <details className="py-3.5">
            <summary className="text-[14.5px] font-semibold">
              Bring your own script
              <span className="mt-0.5 block text-[13.5px] font-normal text-muted">
                Paste timed lines as JSON to use instead of the automatic translation.
              </span>
            </summary>
            <textarea
              rows={4}
              aria-label="Prepared script as JSON"
              className="textarea figure mt-3 text-[13px]"
              value={overrideText}
              onChange={(e) => handleOverrideChange(e.target.value)}
              placeholder='[{"start": 0.2, "end": 2.4, "text": "Hola a todos, bienvenidos."}]'
            />
            {overrideError && <p className="mt-1.5 text-[13px] text-danger">{overrideError}</p>}
          </details>
        </div>
      </section>

      {/* Go */}
      <div className="mt-8 flex flex-col-reverse items-stretch gap-4 sm:flex-row sm:items-center sm:justify-between">
        <p className="text-[13.5px] text-muted">
          {!selectedFile
            ? "Add a video to continue."
            : payOnSubmit
              ? `${formatEur(feeCents)} comes off your balance when the upload is in. If the dub fails, it goes back.`
              : billingEnabled
                ? "Nothing is charged until you confirm the fee on the next screen."
                : guided
                ? "It pauses for your voice and script check before rendering."
                : "You can follow the progress on the next screen."}
        </p>
        <button
          type="button"
          className="btn btn-primary btn-lg"
          disabled={!selectedFile || submitting}
          onClick={() => onSubmit(payOnSubmit ? feeCents : null)}
        >
          {submitting && <Spinner />}
          {submitLabel}
        </button>
      </div>

      {submitting && uploadProgress != null && (
        <div className="progress mt-4" role="progressbar" aria-valuenow={uploadProgress} aria-valuemin={0} aria-valuemax={100} aria-label="Upload progress">
          <span style={{ width: `${uploadProgress}%` }} />
        </div>
      )}
    </div>
  );
}
