export type JobStatus =
  | "queued"
  | "running"
  | "awaiting_review"
  | "completed"
  | "failed"
  | "cancelled";

export type StageName = "stems" | "director" | "voice" | "lipsync";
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
  energy_offset_db?: number;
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
  energy_offset_db?: number;
}

export interface PipelineOptions {
  source_lang: string;
  target_lang: string;
  accent: string;
  accent_style_prompt: string;
  multi_speaker: boolean;
  mix_room_tone: boolean;
  target_lufs: number;
  enable_subtitles: boolean;
  burn_subtitles: boolean;
  start_from_stage?: StageName;
  stop_after_stage?: StageName | null;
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

export interface JobTelemetry {
  engine_mode: string;
  cold_start_s?: number | null;
  vertex_director_cost_usd: number;
  vertex_tts_cost_usd: number;
  l4_gpu_s: number;
  l4_estimated_cost_usd: number;
  ambience_leveler_applied?: boolean | null;
  music_rms_db?: number | null;
  crowd_rms_db?: number | null;
  spans_rendered?: number | null;
}

export interface JobRecord {
  id: string;
  filename: string;
  status: JobStatus;
  progress: number;
  current_stage?: StageName | null;
  error?: string | null;
  mock_mode: boolean;
  owner_uid?: string;
  owner_email?: string;
  source_gcs_object?: string;
  queue_state?: string | null;
  queue_position?: number | null;
  options: PipelineOptions;
  stages: StageState[];
  segments: SpeechSegment[];
  speaker_casting: Record<string, string>;
  artifacts: Record<string, string>;
  artifact_urls?: Record<string, string>;
  telemetry?: JobTelemetry;
  logs: string[];
  created_at: string;
  updated_at: string;
}

export interface AuthConfigResponse {
  auth_required: boolean;
  storage_backend: "local" | "gcp" | string;
  firebase: {
    apiKey?: string;
    authDomain?: string;
    projectId?: string;
    appId?: string;
  };
}

export interface AuthUserResponse {
  uid: string;
  email: string;
  name: string;
  picture: string;
  allowed: boolean;
}

export interface SignUploadResponse {
  upload_id: string;
  gcs_object: string;
  upload_url: string;
  content_type: string;
  expires_in_s: number;
}

export interface HealthResponse {
  status: "ok";
  version: string;
  storage_backend: string;
  auth_required: boolean;
  mock_pipeline: boolean;
  cuda_available: boolean;
  gpu_name?: string | null;
  ffmpeg_available: boolean;
  cpp_engines?: Record<string, boolean>;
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
  storage_backend: string;
}

export interface SSEEventPayload {
  type: "snapshot" | "stage" | "log" | "completed" | "failed" | "heartbeat";
  job_id: string;
  timestamp: string;
  payload: Record<string, unknown>;
}
