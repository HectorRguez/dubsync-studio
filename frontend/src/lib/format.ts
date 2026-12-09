import type { JobRecord, LanguageOption, PricingModelInfo, StageName } from "../types";

/** 75 → "1:15" */
export function formatClock(sec: number | null | undefined): string {
  if (sec == null || !Number.isFinite(sec) || sec < 0) return "0:00";
  const whole = Math.floor(sec);
  const m = Math.floor(whole / 60);
  const s = whole % 60;
  return `${m}:${s.toString().padStart(2, "0")}`;
}

/** 75.34 → "1:15.3", for script cues where tenths matter. */
export function formatCue(sec: number | null | undefined): string {
  if (sec == null || !Number.isFinite(sec) || sec < 0) return "0:00.0";
  const tenths = Math.round(sec * 10);
  const m = Math.floor(tenths / 600);
  const s = Math.floor((tenths % 600) / 10);
  return `${m}:${s.toString().padStart(2, "0")}.${tenths % 10}`;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

const dayFormat = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short" });
const timeFormat = new Intl.DateTimeFormat("en-GB", { hour: "2-digit", minute: "2-digit" });

/** "Today, 17:24" · "8 Dec, 17:24" */
export function formatWhen(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  const today = new Date();
  const sameDay =
    d.getFullYear() === today.getFullYear() &&
    d.getMonth() === today.getMonth() &&
    d.getDate() === today.getDate();
  return `${sameDay ? "Today" : dayFormat.format(d)}, ${timeFormat.format(d)}`;
}

/** "SPEAKER_00" → "Speaker 1". Anything else is shown as written. */
export function speakerName(id: string | null | undefined): string {
  const raw = (id ?? "SPEAKER_00").trim();
  const match = /^speaker[_\s-]?(\d+)$/i.exec(raw);
  if (match) return `Speaker ${Number(match[1]) + 1}`;
  return raw.replace(/_/g, " ");
}

/** One hue per speaker, so a voice can be followed down the script. */
const SPEAKER_HUES = ["#0f6a6a", "#b0481c", "#3f6d1f", "#8a3b5c", "#2f5d8a", "#7a5d00"];
export function speakerHue(index: number): string {
  return SPEAKER_HUES[((index % SPEAKER_HUES.length) + SPEAKER_HUES.length) % SPEAKER_HUES.length];
}

export function languageName(code: string, languages: LanguageOption[]): string {
  return languages.find((l) => l.code === code)?.label ?? code.toUpperCase();
}

/** Minutes charged for a clip: every started billing interval counts. */
export function billedMinutesFor(durationS: number | null | undefined, pricing: PricingModelInfo): number {
  const interval = Math.max(1, pricing.interval_minutes);
  const seconds = durationS && durationS > 0 ? durationS : 60;
  return Math.max(1, Math.ceil(seconds / (60 * interval)) * interval);
}

export type StatusTone = "turn" | "working" | "good" | "danger" | "idle";

/** What a project is waiting for, in the words a person would use. */
export function projectStatus(job: JobRecord): { label: string; tone: StatusTone } {
  switch (job.status) {
    case "awaiting_payment":
      return { label: "Pay to start", tone: "turn" };
    case "awaiting_review":
      return { label: job.voice_approved ? "Check the script" : "Check the voice", tone: "turn" };
    case "queued":
      return { label: "Waiting to start", tone: "working" };
    case "running":
      return { label: "Dubbing", tone: "working" };
    case "completed":
      return { label: "Finished", tone: "good" };
    case "failed":
      return { label: "Stopped", tone: "danger" };
    case "cancelled":
      return { label: "Cancelled", tone: "idle" };
    default:
      return { label: job.status, tone: "idle" };
  }
}

export const STAGE_ORDER: StageName[] = ["stems", "director", "voice", "lipsync"];

/** The four pipeline stages, said plainly. */
export const STAGE_COPY: Record<StageName, { short: string; now: string; detail: string }> = {
  stems: {
    short: "Separate speech and ambience",
    now: "Separating speech from the room",
    detail: "Lifting the voices away from music, effects and background sound so both can be kept.",
  },
  director: {
    short: "Direct the script and cast voices",
    now: "Directing the script and casting voices",
    detail: "Transcribing, translating to fit the timing of each line, and designing a voice for each speaker.",
  },
  voice: {
    short: "Record and master the dubbed audio",
    now: "Mastering the dubbed audio",
    detail: "Recording every line in the new voice and mixing it back over the original ambience.",
  },
  lipsync: {
    short: "Render lip-sync",
    now: "Rendering lip-sync",
    detail: "Redrawing mouth movement to match the new words. This is the longest part.",
  },
};

export function hasFinalCut(job: JobRecord): boolean {
  return Boolean(job.artifacts["final_dubbed.mp4"]);
}

export function isWorking(job: JobRecord): boolean {
  return job.status === "queued" || job.status === "running";
}

/** Everyone who speaks in a project, in a stable order, so colours and names never shuffle. */
export function speakersOf(job: JobRecord, segments = job.segments): string[] {
  return Array.from(
    new Set([
      ...Object.keys(job.speaker_casting ?? {}),
      ...(job.voice_previews ?? []).map((vp) => vp.speaker_id),
      ...segments.map((s) => s.speaker_id || "SPEAKER_00"),
    ]),
  ).sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
}
