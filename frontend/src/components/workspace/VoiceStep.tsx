import { useEffect, useRef, useState } from "react";
import { ArrowRight, Check, RefreshCw } from "lucide-react";
import { resolveArtifactUrl } from "../../api";
import { speakerHue, speakerName, speakersOf } from "../../lib/format";
import type { JobRecord } from "../../types";
import { AudioPlayer } from "../ui/AudioPlayer";
import { Spinner } from "../ui/bits";

interface VoiceStepProps {
  job: JobRecord;
  saving: boolean;
  regeneratingSpeaker: string | null;
  onSavePlan: (payload: {
    speaker_casting?: Record<string, string>;
    voice_approved?: boolean;
  }) => Promise<void>;
  onRegenerateVoice: (payload: {
    speaker_id: string;
    casting_prompt: string;
    sample_text?: string;
  }) => Promise<void>;
  onContinue: () => void;
}

const SLOT_COPY: Record<string, string> = {
  left: "on the left of the frame",
  right: "on the right of the frame",
};

/** Step 2: hear each speaker's new voice, direct it, and say when it's right. */
export function VoiceStep({
  job,
  saving,
  regeneratingSpeaker,
  onSavePlan,
  onRegenerateVoice,
  onContinue,
}: VoiceStepProps) {
  const [casting, setCasting] = useState<Record<string, string>>(job.speaker_casting ?? {});
  const [sampleTexts, setSampleTexts] = useState<Record<string, string>>({});
  // What has been typed here and not yet sent anywhere, per speaker.
  const editedCasting = useRef<Set<string>>(new Set());
  const editedSamples = useRef<Set<string>>(new Set());
  const castingRef = useRef(casting);
  castingRef.current = casting;
  const onSavePlanRef = useRef(onSavePlan);
  onSavePlanRef.current = onSavePlan;

  // Take what the server has, but never over something still being typed: recording a new
  // sample for one speaker must not wipe the direction written for another.
  useEffect(() => {
    setCasting((prev) => {
      const next: Record<string, string> = { ...(job.speaker_casting ?? {}) };
      for (const spk of editedCasting.current) if (prev[spk] !== undefined) next[spk] = prev[spk];
      return next;
    });
    setSampleTexts((prev) => {
      const next: Record<string, string> = {};
      for (const vp of job.voice_previews ?? []) next[vp.speaker_id] = vp.sample_text;
      for (const spk of editedSamples.current) if (prev[spk] !== undefined) next[spk] = prev[spk];
      return next;
    });
  }, [job.id, job.updated_at]);

  // Leaving the step keeps any direction that was typed but not yet used.
  useEffect(
    () => () => {
      if (editedCasting.current.size === 0) return;
      void onSavePlanRef.current({ speaker_casting: castingRef.current }).catch(() => {});
    },
    [],
  );

  const previews = new Map((job.voice_previews ?? []).map((vp) => [vp.speaker_id, vp]));
  const speakers = speakersOf(job);
  const hasAnyPreview = previews.size > 0;
  const voiceApproved = Boolean(job.voice_approved);
  const finished = job.status === "completed";
  const busy = saving || Boolean(regeneratingSpeaker);

  const approve = async () => {
    await onSavePlan({ speaker_casting: casting, voice_approved: true });
    editedCasting.current.clear();
    onContinue();
  };

  const carryOn = async () => {
    if (editedCasting.current.size > 0) {
      await onSavePlan({ speaker_casting: casting });
      editedCasting.current.clear();
    }
    onContinue();
  };

  const regenerate = async (spk: string, sampleText: string) => {
    await onRegenerateVoice({
      speaker_id: spk,
      casting_prompt: casting[spk] ?? "",
      sample_text: sampleText,
    });
    editedCasting.current.delete(spk);
    editedSamples.current.delete(spk);
  };

  return (
    <div className="mx-auto max-w-[760px]">
      <h2 className="display text-[26px] sm:text-[32px]">
        {speakers.length > 1 ? "Listen to the voices" : "Listen to the voice"}
      </h2>
      <p className="mt-2.5 max-w-[58ch] text-muted">
        This is how {speakers.length > 1 ? "each speaker" : "the speaker"} will sound in the dub. If it isn't
        right, change the direction and record another sample. Samples are free.
      </p>

      <div className="mt-7 space-y-5">
        {speakers.map((spk, idx) => {
          const preview = previews.get(spk);
          const rawUrl = preview ? resolveArtifactUrl(job, preview.artifact_name) : undefined;
          // A new recording keeps its file name. Signed cloud addresses are already unique per
          // signing and reject extra parameters, so only local addresses get a version tag.
          const stamp = preview?.updated_at ?? job.updated_at;
          const signed = rawUrl ? /^https?:\/\//.test(rawUrl) && rawUrl.includes("X-Goog-") : false;
          const url = rawUrl
            ? signed
              ? rawUrl
              : `${rawUrl}${rawUrl.includes("?") ? "&" : "?"}v=${encodeURIComponent(stamp)}`
            : undefined;
          const recording = regeneratingSpeaker === spk;
          const firstLine =
            job.segments.find((s) => (s.speaker_id || "SPEAKER_00") === spk)?.translated_text ?? "";
          const sampleText = sampleTexts[spk] ?? firstLine;
          const slot = preview?.speaker_slot ?? "auto";

          return (
            <article key={spk} className="card overflow-hidden" aria-label={speakerName(spk)}>
              <header className="flex items-center gap-2.5 border-b border-line px-5 py-3.5 sm:px-6">
                <span className="h-2.5 w-2.5 rounded-full" style={{ background: speakerHue(idx) }} />
                <h3 className="text-[15px] font-semibold">{speakerName(spk)}</h3>
                {SLOT_COPY[slot] && <span className="text-[13.5px] text-muted">{SLOT_COPY[slot]}</span>}
              </header>

              <div className="px-5 py-6 sm:px-6">
                {recording ? (
                  <div className="flex items-center gap-4" role="status">
                    <span className="grid h-14 w-14 shrink-0 place-items-center rounded-full bg-accent">
                      <Spinner size={22} />
                    </span>
                    <div>
                      <p className="font-semibold">Recording a new sample</p>
                      <p className="text-[13.5px] text-muted">This takes about 20 seconds.</p>
                    </div>
                  </div>
                ) : url ? (
                  <>
                    <AudioPlayer
                      key={`${url}#${stamp}`}
                      src={url}
                      size="large"
                      label={`${speakerName(spk)} voice sample`}
                      durationHint={preview?.duration_s}
                    />
                    <blockquote className="spoken mt-5 text-[21px] sm:text-[23px]">
                      “{preview?.sample_text}”
                    </blockquote>
                  </>
                ) : (
                  <div className="flex items-center gap-4">
                    <span className="grid h-14 w-14 shrink-0 place-items-center rounded-full border border-dashed border-line-strong text-muted">
                      <RefreshCw size={20} aria-hidden="true" />
                    </span>
                    <div>
                      <p className="font-semibold">No sample yet</p>
                      <p className="text-[13.5px] text-muted">
                        Record one to hear this voice. It takes about 20 seconds.
                      </p>
                    </div>
                  </div>
                )}
              </div>

              <div className="border-t border-line bg-canvas px-5 py-5 sm:px-6">
                <label htmlFor={`voice-direction-${spk}`} className="field-label">
                  Voice direction
                </label>
                <textarea
                  id={`voice-direction-${spk}`}
                  rows={3}
                  className="textarea"
                  disabled={busy}
                  value={casting[spk] ?? ""}
                  onChange={(e) => {
                    editedCasting.current.add(spk);
                    setCasting((prev) => ({ ...prev, [spk]: e.target.value }));
                  }}
                  placeholder="Adult man in his thirties, warm baritone, natural Madrid cadence"
                />

                <details className="mt-3">
                  <summary className="inline-block text-[13.5px] font-semibold text-muted underline decoration-line-strong underline-offset-4 hover:text-fg">
                    Try it on a different line
                  </summary>
                  <textarea
                    rows={2}
                    aria-label={`Sample line for ${speakerName(spk)}`}
                    className="textarea mt-2.5"
                    disabled={busy}
                    value={sampleText}
                    onChange={(e) => {
                      editedSamples.current.add(spk);
                      setSampleTexts((prev) => ({ ...prev, [spk]: e.target.value }));
                    }}
                  />
                </details>

                <button
                  type="button"
                  className="btn btn-secondary mt-4"
                  disabled={busy}
                  onClick={() => void regenerate(spk, sampleText).catch(() => {})}
                >
                  {recording ? <Spinner /> : <RefreshCw size={16} aria-hidden="true" />}
                  {recording ? "Recording" : url ? "Regenerate sample" : "Record a sample"}
                </button>
              </div>
            </article>
          );
        })}
      </div>

      <div className="sticky bottom-0 z-10 -mx-4 mt-8 border-t border-line bg-canvas/95 px-4 py-4 backdrop-blur sm:mx-0 sm:px-0">
        <div className="flex flex-col-reverse items-stretch gap-3 sm:flex-row sm:items-center sm:justify-between">
          <p className="text-[13.5px] text-muted">
            {voiceApproved ? (
              <span className="inline-flex items-center gap-1.5 font-semibold text-good">
                <Check size={16} strokeWidth={2.6} aria-hidden="true" />
                Voice approved
              </span>
            ) : hasAnyPreview ? (
              "Recording a new sample replaces the old one."
            ) : (
              "Record at least one sample so you can hear the voice before approving it."
            )}
          </p>
          {voiceApproved || finished ? (
            <button
              type="button"
              className="btn btn-primary btn-lg"
              disabled={busy}
              onClick={() => void carryOn().catch(() => {})}
            >
              {saving && <Spinner />}
              Continue to script
              <ArrowRight size={18} aria-hidden="true" />
            </button>
          ) : (
            <button
              type="button"
              className="btn btn-primary btn-lg"
              disabled={busy || !hasAnyPreview}
              onClick={() => void approve().catch(() => {})}
            >
              {saving && <Spinner />}
              Looks good — continue to script
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
