export type JobStatus =
  | "awaiting_payment"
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

export interface VoicePreviewRecord {
  speaker_id: string;
  speaker_slot: FaceSlot;
  artifact_name: string;
  sample_text: string;
  casting_prompt: string;
  duration_s: number;
  updated_at: string;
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
  duration_s?: number;
  billed_minutes?: number;
  price_cents?: number;
  currency?: string;
  paid?: boolean;
  balance_used_cents?: number;
  stripe_session_id?: string;
  voice_previews?: VoicePreviewRecord[];
  voice_approved?: boolean;
  script_approved?: boolean;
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

export interface TopUpPackInfo {
  id: string;
  label: string;
  amount_cents: number;
  price_cents: number;
  estimated_minutes: number;
  currency: string;
}

export interface PricingModelInfo {
  price_per_minute_cents: number;
  interval_minutes: number;
  min_topup_cents: number;
  max_topup_cents: number;
  welcome_bonus_cents: number;
  currency: string;
}

export interface QuoteResponse {
  duration_s: number;
  estimated_minutes: number;
  billed_minutes: number;
  billing_units: number;
  price_per_minute_cents: number;
  price_cents: number;
  balance_price_cents: number;
  currency: string;
  balance_cents: number;
  balance_to_apply_cents: number;
  missing_cents: number;
  has_enough_balance: boolean;
}

export interface CheckoutResponse {
  paid: boolean;
  paid_with_balance: boolean;
  already_paid: boolean;
  balance_cents: number;
  checkout_url?: string | null;
  job?: JobRecord | null;
}

export interface AuthConfigResponse {
  auth_required: boolean;
  storage_backend: "local" | "gcp" | string;
  billing_enabled?: boolean;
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
  balance_cents: number;
  currency: string;
  welcome_bonus_granted: boolean;
  billing_enabled: boolean;
  stripe_enabled: boolean;
  pricing: PricingModelInfo;
  topup_packs: TopUpPackInfo[];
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
  billing_enabled?: boolean;
  stripe_enabled?: boolean;
  pricing?: PricingModelInfo;
  topup_packs?: TopUpPackInfo[];
}

export interface SSEEventPayload {
  type: "snapshot" | "stage" | "log" | "completed" | "failed" | "heartbeat";
  job_id: string;
  timestamp: string;
  payload: Record<string, unknown>;
}
