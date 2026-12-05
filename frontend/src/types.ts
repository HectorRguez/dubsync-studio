export type JobStatus = "queued" | "running" | "completed" | "failed";
export type StageName = "stems" | "asr" | "translate" | "voice" | "lipsync";
export type StageStatus = "pending" | "running" | "completed" | "skipped" | "failed";

export interface SpeechSegment {
  index: number;
  start: number;
  end: number;
  text: string;
  translated_text?: string | null;
}

export interface SegmentOverride {
  start: number;
  end: number;
  text: string;
  source_text?: string;
}

export interface PipelineOptions {
  source_lang: string;
  target_lang: string;
  accent: string;
  stem_model: "mel_band_roformer_ep3005" | "bs_roformer_ep317";
  asr_engine: "parakeet_qwen3_aligned" | "parakeet_onnx" | "qwen3_asr_aligned";
  pause_threshold_s: number;
  translation_provider: "openai_compatible" | "local_qwen25" | "override_only";
  voice_strategy:
    | "bootstrap_seedvc_qwen3_icl"
    | "native_chatterboxvc"
    | "qwen3_direct_icl";
  lipsync_engine: "latentsync_v16" | "musetalk_v15" | "none";
  inference_steps: number;
  guidance_scale: number;
  face_sr: "none" | "codeformer" | "gpen";
  mix_room_tone: boolean;
  target_lufs: number;
  speaker_gender_hint: "auto" | "male" | "female";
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

export interface ModelOption {
  id: string;
  label: string;
  license: string;
  description: string;
}

export interface ConfigDefaultsResponse {
  languages: LanguageOption[];
  stem_models: ModelOption[];
  asr_engines: ModelOption[];
  voice_strategies: ModelOption[];
  lipsync_engines: ModelOption[];
  face_sr_options: ModelOption[];
  default_options: PipelineOptions;
  mock_pipeline: boolean;
}

export interface SSEEventPayload {
  type: "snapshot" | "stage" | "log" | "completed" | "failed" | "heartbeat";
  job_id: string;
  timestamp: string;
  payload: Record<string, unknown>;
}
