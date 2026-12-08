import { apiUrl } from "./config";
import { getFreshIdToken } from "./firebase";
import type {
  AuthConfigResponse,
  AuthUserResponse,
  CheckoutResponse,
  ConfigDefaultsResponse,
  HealthResponse,
  JobRecord,
  PipelineOptions,
  QuoteResponse,
  SignUploadResponse,
  SpeechSegment,
  StageName,
} from "./types";

async function authHeaders(extra?: Record<string, string>): Promise<Record<string, string>> {
  const headers: Record<string, string> = { ...(extra ?? {}) };
  const token = await getFreshIdToken();
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }
  return headers;
}

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function parseJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      const txt = await res.text().catch(() => "");
      if (txt) detail = txt.slice(0, 240);
    }
    throw new ApiError(detail, res.status);
  }
  return (await res.json()) as T;
}

export function formatEur(cents: number): string {
  return `€${(Math.max(0, cents) / 100).toFixed(2)}`;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(apiUrl("/api/health"));
  return parseJson<HealthResponse>(res);
}

export async function fetchAuthConfig(): Promise<AuthConfigResponse> {
  const res = await fetch(apiUrl("/api/auth/config"));
  return parseJson<AuthConfigResponse>(res);
}

export async function fetchAuthMe(): Promise<AuthUserResponse> {
  const res = await fetch(apiUrl("/api/auth/me"), {
    headers: await authHeaders(),
  });
  return parseJson<AuthUserResponse>(res);
}

export async function fetchConfigDefaults(): Promise<ConfigDefaultsResponse> {
  const res = await fetch(apiUrl("/api/config/defaults"), {
    headers: await authHeaders(),
  });
  return parseJson<ConfigDefaultsResponse>(res);
}

export async function quoteVideo(duration_s: number): Promise<QuoteResponse> {
  const res = await fetch(apiUrl("/api/quote"), {
    method: "POST",
    headers: await authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ duration_s }),
  });
  return parseJson<QuoteResponse>(res);
}

export async function createBalanceCheckout(
  payload: { pack_id: string } | { amount_cents: number },
): Promise<{ checkout_url: string }> {
  const res = await fetch(apiUrl("/api/balance/checkout"), {
    method: "POST",
    headers: await authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  return parseJson<{ checkout_url: string }>(res);
}

export async function verifyBalanceCheckout(
  sessionId: string,
): Promise<{ credited: boolean; balance_cents: number }> {
  const res = await fetch(apiUrl("/api/balance/verify"), {
    method: "POST",
    headers: await authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ session_id: sessionId }),
  });
  return parseJson<{ credited: boolean; balance_cents: number }>(res);
}

export async function checkoutJob(jobId: string): Promise<CheckoutResponse> {
  const res = await fetch(apiUrl(`/api/jobs/${jobId}/checkout`), {
    method: "POST",
    headers: await authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({}),
  });
  return parseJson<CheckoutResponse>(res);
}

export async function regenerateVoicePreview(
  jobId: string,
  payload: {
    speaker_id?: string;
    casting_prompt?: string;
    sample_text?: string;
    accent?: string;
    accent_style_prompt?: string;
  },
): Promise<JobRecord> {
  const res = await fetch(apiUrl(`/api/jobs/${jobId}/voice-preview`), {
    method: "POST",
    headers: await authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  return parseJson<JobRecord>(res);
}

export async function listJobs(): Promise<JobRecord[]> {
  const res = await fetch(apiUrl("/api/jobs"), {
    headers: await authHeaders(),
  });
  return parseJson<JobRecord[]>(res);
}

export async function getJob(jobId: string): Promise<JobRecord> {
  const res = await fetch(apiUrl(`/api/jobs/${jobId}`), {
    headers: await authHeaders(),
  });
  return parseJson<JobRecord>(res);
}

function putFileWithProgress(
  url: string,
  file: File,
  contentType: string,
  onProgress?: (pct: number) => void,
): Promise<void> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("PUT", url, true);
    xhr.setRequestHeader("Content-Type", contentType);
    xhr.upload.onprogress = (evt) => {
      if (evt.lengthComputable && onProgress) {
        onProgress(Math.round((evt.loaded / evt.total) * 100));
      }
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        onProgress?.(100);
        resolve();
      } else {
        reject(new Error(`GCS direct upload failed (HTTP ${xhr.status})`));
      }
    };
    xhr.onerror = () => reject(new Error("Network error uploading video to Google Cloud Storage."));
    xhr.send(file);
  });
}

export async function createJob(
  file: File,
  options: PipelineOptions,
  storageBackend: string,
  onUploadProgress?: (pct: number) => void,
  durationSeconds?: number | null,
): Promise<JobRecord> {
  if (storageBackend === "gcp") {
    const contentType = file.type || "video/mp4";
    const signRes = await fetch(apiUrl("/api/uploads/sign"), {
      method: "POST",
      headers: await authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({
        filename: file.name,
        content_type: contentType,
        size_bytes: file.size,
      }),
    });
    const signed = await parseJson<SignUploadResponse>(signRes);

    await putFileWithProgress(signed.upload_url, file, signed.content_type, onUploadProgress);

    const jobRes = await fetch(apiUrl("/api/jobs/cloud"), {
      method: "POST",
      headers: await authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({
        filename: file.name,
        gcs_object: signed.gcs_object,
        duration_s: durationSeconds && durationSeconds > 0 ? durationSeconds : undefined,
        options,
      }),
    });
    return parseJson<JobRecord>(jobRes);
  }

  onUploadProgress?.(50);
  const form = new FormData();
  form.append("file", file);
  form.append("options", JSON.stringify(options));
  if (durationSeconds && durationSeconds > 0) {
    form.append("duration_s", String(durationSeconds));
  }
  const res = await fetch(apiUrl("/api/jobs"), {
    method: "POST",
    headers: await authHeaders(),
    body: form,
  });
  onUploadProgress?.(100);
  return parseJson<JobRecord>(res);
}

export async function updateJobPlan(
  jobId: string,
  payload: {
    segments?: SpeechSegment[];
    speaker_casting?: Record<string, string>;
    options?: PipelineOptions;
    voice_approved?: boolean;
    script_approved?: boolean;
  },
): Promise<JobRecord> {
  const res = await fetch(apiUrl(`/api/jobs/${jobId}/plan`), {
    method: "PATCH",
    headers: await authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  return parseJson<JobRecord>(res);
}

export async function runJobStages(
  jobId: string,
  startFrom: StageName,
  stopAfter: StageName | null = null,
): Promise<JobRecord> {
  const res = await fetch(apiUrl(`/api/jobs/${jobId}/run`), {
    method: "POST",
    headers: await authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      start_from_stage: startFrom,
      stop_after_stage: stopAfter,
    }),
  });
  return parseJson<JobRecord>(res);
}

export async function cancelJob(jobId: string): Promise<JobRecord> {
  const res = await fetch(apiUrl(`/api/jobs/${jobId}/cancel`), {
    method: "POST",
    headers: await authHeaders(),
  });
  return parseJson<JobRecord>(res);
}

export async function deleteJob(jobId: string): Promise<void> {
  const res = await fetch(apiUrl(`/api/jobs/${jobId}`), {
    method: "DELETE",
    headers: await authHeaders(),
  });
  if (!res.ok && res.status !== 204) {
    await parseJson(res);
  }
}

export function resolveArtifactUrl(job: JobRecord, name: string): string | undefined {
  const direct = job.artifact_urls?.[name];
  if (direct && (direct.startsWith("http://") || direct.startsWith("https://"))) {
    return direct;
  }
  const rel = direct ?? job.artifacts[name];
  return rel ? apiUrl(rel) : undefined;
}
