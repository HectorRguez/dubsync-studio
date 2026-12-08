import { apiUrl } from "./config";
import { getFreshIdToken } from "./firebase";
import type {
  AuthConfigResponse,
  AuthUserResponse,
  ConfigDefaultsResponse,
  HealthResponse,
  JobRecord,
  PipelineOptions,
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
    throw new Error(detail);
  }
  return (await res.json()) as T;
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
        options,
      }),
    });
    return parseJson<JobRecord>(jobRes);
  }

  onUploadProgress?.(50);
  const form = new FormData();
  form.append("file", file);
  form.append("options", JSON.stringify(options));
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
