import { apiUrl } from "./config";
import type {
  ConfigDefaultsResponse,
  HealthResponse,
  JobRecord,
  PipelineOptions,
  SSEEventPayload,
} from "./types";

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

export async function fetchConfigDefaults(): Promise<ConfigDefaultsResponse> {
  const res = await fetch(apiUrl("/api/config/defaults"));
  return parseJson<ConfigDefaultsResponse>(res);
}

export async function listJobs(): Promise<JobRecord[]> {
  const res = await fetch(apiUrl("/api/jobs"));
  return parseJson<JobRecord[]>(res);
}

export async function getJob(jobId: string): Promise<JobRecord> {
  const res = await fetch(apiUrl(`/api/jobs/${jobId}`));
  return parseJson<JobRecord>(res);
}

export async function createJob(
  file: File,
  options: PipelineOptions,
  dialectAnchorFile?: File | null,
): Promise<JobRecord> {
  const form = new FormData();
  form.append("file", file);
  form.append("options", JSON.stringify(options));
  if (dialectAnchorFile) {
    form.append("dialect_anchor", dialectAnchorFile);
  }

  const res = await fetch(apiUrl("/api/jobs"), {
    method: "POST",
    body: form,
  });
  return parseJson<JobRecord>(res);
}

export async function deleteJob(jobId: string): Promise<void> {
  const res = await fetch(apiUrl(`/api/jobs/${jobId}`), { method: "DELETE" });
  if (!res.ok && res.status !== 204) {
    await parseJson(res);
  }
}

export function artifactUrl(relativeOrName: string): string {
  return apiUrl(relativeOrName);
}

export function subscribeToJobEvents(
  jobId: string,
  handlers: {
    onSnapshot?: (job: JobRecord) => void;
    onStage?: (job: JobRecord) => void;
    onLog?: (line: string) => void;
    onCompleted?: (job: JobRecord) => void;
    onFailed?: (job: JobRecord, error?: string) => void;
    onError?: () => void;
  },
): () => void {
  const es = new EventSource(apiUrl(`/api/jobs/${jobId}/events`));

  const parse = (e: MessageEvent): SSEEventPayload | null => {
    try {
      return JSON.parse(e.data) as SSEEventPayload;
    } catch {
      return null;
    }
  };

  es.addEventListener("snapshot", (e) => {
    const evt = parse(e as MessageEvent);
    if (evt?.payload) handlers.onSnapshot?.(evt.payload as unknown as JobRecord);
  });

  es.addEventListener("stage", (e) => {
    const evt = parse(e as MessageEvent);
    const job = evt?.payload?.job as JobRecord | undefined;
    if (job) handlers.onStage?.(job);
  });

  es.addEventListener("log", (e) => {
    const evt = parse(e as MessageEvent);
    const line = evt?.payload?.line;
    if (typeof line === "string") handlers.onLog?.(line);
  });

  es.addEventListener("completed", (e) => {
    const evt = parse(e as MessageEvent);
    const job = evt?.payload?.job as JobRecord | undefined;
    if (job) handlers.onCompleted?.(job);
    es.close();
  });

  es.addEventListener("failed", (e) => {
    const evt = parse(e as MessageEvent);
    const job = evt?.payload?.job as JobRecord | undefined;
    const error = typeof evt?.payload?.error === "string" ? evt.payload.error : undefined;
    if (job) handlers.onFailed?.(job, error);
    es.close();
  });

  es.onerror = () => {
    handlers.onError?.();
  };

  return () => {
    es.close();
  };
}
