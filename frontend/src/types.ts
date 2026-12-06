export type JobStatus = "queued" | "running" | "completed" | "failed";
export type StageName = "stems" | "asr" | "translate" | "voice" | "lipsync";
export type StageStatus = "pending" | "running" | "completed" | "skipped" | "failed";
export type FaceSlot = "auto" | "left" | "right";

export interface SpeechSegment {
  index: number;
  start: number;
  end: number;
  text: string;
  speaker_id?: string;
  speaker_slot?: FaceSlot;
  translated_text?: string | null;
  placed_start?: number | null;
  placed_end?: number | null;
}

export interface SegmentOverride {
  start: number;
  end: number;
  text: string;
  source_text?: string;
  speaker_id?: string;
  speaker_slot?: FaceSlot;
}

export interface PipelineOptions {
  source_lang: string;
  target_lang: string;
  accent: string;
  accent_style_prompt: string;
  dialect_anchor_path?: string | null;
  multi_speaker: boolean;
  speaker_gender_hint: "auto" | "male" | "female";
  pause_threshold_s: number;
  inference_steps: number;
  guidance_scale: number;
  mix_room_tone: boolean;
  target_lufs: number;
  enable_subtitles: boolean;
  burn_subtitles: boolean;
  segments_override?: SegmentOverride[] | null;
}

export interface StageState {
  name: StageName;
  label: string;
  status: StageStatus;
  progress: number;
  message: string;
  started_at?: string | null;
  completed_at?: string | null;
  duration_s?: number | null;
}

export interface JobRecord {
  id: string;
  filename: string;
  status: JobStatus;
  progress: number;
  current_stage?: StageName | null;
  error?: string | null;
  mock_mode: boolean;
  options: PipelineOptions;
  stages: StageState[];
  segments: SpeechSegment[];
  artifacts: Record<string, string>;
  logs: string[];
  created_at: string;
  updated_at: string;
}

export interface HealthResponse {
  status: "ok";
  version: string;
  mock_pipeline: boolean;
  cuda_available: boolean;
  gpu_name?: string | null;
  ffmpeg_available: boolean;
  venvs: Record<string, boolean>;
}

export interface LanguageOption {
  code: string;
  label: string;
  accents: string[];
}

export interface StackComponentInfo {
  stage: StageName;
  name: string;
  model: string;
  license: string;
  description: string;
}

export interface SubtitleDefaults {
  enable_subtitles: boolean;
  burn_subtitles: boolean;
  max_chars_per_line: number;
  max_lines: number;
  formats: string[];
}

export interface ConfigDefaultsResponse {
  languages: LanguageOption[];
  stack: StackComponentInfo[];
  subtitles: SubtitleDefaults;
  default_options: PipelineOptions;
  mock_pipeline: boolean;
}

export interface SSEEventPayload {
  type: "snapshot" | "stage" | "log" | "completed" | "failed" | "heartbeat";
  job_id: string;
  timestamp: string;
  payload: Record<string, unknown>;
}
