import { useCallback, useEffect, useState } from "react";
import { AlertCircle } from "lucide-react";
import {
  createJob,
  deleteJob,
  fetchConfigDefaults,
  fetchHealth,
  listJobs,
  subscribeToJobEvents,
} from "./api";
import { ComparisonPlayer } from "./components/ComparisonPlayer";
import { JobHistoryPanel } from "./components/JobHistoryPanel";
import { PipelineConfigDrawer } from "./components/PipelineConfigDrawer";
import { ProgressStepper } from "./components/ProgressStepper";
import { TopBar } from "./components/TopBar";
import { UploadCard } from "./components/UploadCard";
import type {
  ConfigDefaultsResponse,
  HealthResponse,
  JobRecord,
  LanguageOption,
  PipelineOptions,
} from "./types";

const FALLBACK_LANGUAGES: LanguageOption[] = [
  {
    code: "es",
    label: "Spanish",
    accents: [
      "Spain (Castilian Madrid)",
      "Mexico (CDMX)",
      "Colombia (Bogotá)",
      "Argentina (Rioplatense)",
      "Latin America (Neutral)",
    ],
  },
  { code: "en", label: "English", accents: ["General American English", "British English (RP)"] },
  { code: "fr", label: "French", accents: ["Metropolitan French (France)"] },
  { code: "de", label: "German", accents: ["Standard German (Germany)"] },
  { code: "ja", label: "Japanese", accents: ["Standard Tokyo Japanese"] },
];

const INITIAL_OPTIONS: PipelineOptions = {
  source_lang: "en",
  target_lang: "es",
  accent: "Spain (Castilian Madrid)",
  accent_style_prompt: "",
  dialect_anchor_path: null,
  multi_speaker: false,
  speaker_gender_hint: "auto",
  pause_threshold_s: 0.35,
  inference_steps: 20,
  guidance_scale: 1.5,
  mix_room_tone: true,
  target_lufs: -16.0,
  enable_subtitles: true,
  burn_subtitles: false,
  segments_override: null,
};

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [defaults, setDefaults] = useState<ConfigDefaultsResponse | null>(null);
  const [options, setOptions] = useState<PipelineOptions>(INITIAL_OPTIONS);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [dialectAnchorFile, setDialectAnchorFile] = useState<File | null>(null);
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const upsertJob = useCallback((updated: JobRecord) => {
    setJobs((prev) => {
      const idx = prev.findIndex((j) => j.id === updated.id);
      if (idx === -1) return [updated, ...prev];
      const next = [...prev];
      next[idx] = updated;
      return next;
    });
  }, []);

  const refreshAll = useCallback(async () => {
    try {
      const [h, d, existing] = await Promise.all([
        fetchHealth(),
        fetchConfigDefaults(),
        listJobs(),
      ]);
      setHealth(h);
      setDefaults(d);
      setOptions((prev) => ({ ...d.default_options, ...prev }));
      setJobs(existing);
      setActiveJobId((prevId) => prevId ?? existing[0]?.id ?? null);
      setBackendError(null);
    } catch (err) {
      setBackendError((err as Error).message || "Unable to reach DubSync backend");
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  const activeJob = jobs.find((j) => j.id === activeJobId) ?? null;

  // Live SSE stream for the currently selected in-flight job
  useEffect(() => {
    if (!activeJobId) return;
    const current = jobs.find((j) => j.id === activeJobId);
    if (current && (current.status === "completed" || current.status === "failed")) {
      return;
    }

    const unsubscribe = subscribeToJobEvents(activeJobId, {
      onSnapshot: (job) => upsertJob(job),
      onStage: (job) => upsertJob(job),
      onLog: (line) => {
        setJobs((prev) =>
          prev.map((j) =>
            j.id === activeJobId
              ? { ...j, logs: [...j.logs.slice(-249), line] }
              : j,
          ),
        );
      },
      onCompleted: (job) => upsertJob(job),
      onFailed: (job) => upsertJob(job),
    });

    return unsubscribe;
  }, [activeJobId, activeJob?.status, upsertJob]);

  const handleChangeOptions = (patch: Partial<PipelineOptions>) => {
    setOptions((prev) => ({ ...prev, ...patch }));
  };

  const handleSubmit = async () => {
    if (!selectedFile) return;
    setSubmitting(true);
    setActionError(null);
    try {
      const created = await createJob(selectedFile, options, dialectAnchorFile);
      upsertJob(created);
      setActiveJobId(created.id);
      setSelectedFile(null);
      setDialectAnchorFile(null);
    } catch (err) {
      setActionError((err as Error).message || "Failed to create dubbing job");
    } finally {
      setSubmitting(false);
    }
  };

  const handleDeleteJob = async (jobId: string) => {
    try {
      await deleteJob(jobId);
      setJobs((prev) => {
        const remaining = prev.filter((j) => j.id !== jobId);
        if (activeJobId === jobId) {
          setActiveJobId(remaining[0]?.id ?? null);
        }
        return remaining;
      });
    } catch (err) {
      setActionError((err as Error).message || "Failed to delete job");
    }
  };

  const languages = defaults?.languages ?? FALLBACK_LANGUAGES;
  const mockMode = Boolean(health?.mock_pipeline ?? defaults?.mock_pipeline);

  return (
    <div className="min-h-screen bg-studio-bg text-slate-100">
      <TopBar
        health={health}
        backendError={backendError}
        onRefresh={() => void refreshAll()}
      />

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {(backendError || actionError) && (
          <div className="mb-5 flex items-center gap-2.5 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
            <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
            <span>{actionError ?? `Backend connection error: ${backendError}`}</span>
          </div>
        )}

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Primary Workspace */}
          <div className="space-y-5 lg:col-span-8 xl:col-span-9">
            <UploadCard
              languages={languages}
              options={options}
              onChangeOptions={handleChangeOptions}
              selectedFile={selectedFile}
              onSelectFile={setSelectedFile}
              submitting={submitting}
              onSubmit={() => void handleSubmit()}
            />

            <PipelineConfigDrawer
              defaults={defaults}
              options={options}
              onChangeOptions={handleChangeOptions}
              dialectAnchorFile={dialectAnchorFile}
              onSelectDialectAnchorFile={setDialectAnchorFile}
              mockMode={mockMode}
            />

            {activeJob && <ProgressStepper job={activeJob} />}

            {activeJob && activeJob.status === "completed" && (
              <ComparisonPlayer job={activeJob} />
            )}
          </div>

          {/* Sidebar: Job History */}
          <div className="lg:col-span-4 xl:col-span-3">
            <JobHistoryPanel
              jobs={jobs}
              activeJobId={activeJobId}
              onSelect={(job) => setActiveJobId(job.id)}
              onDelete={(id) => void handleDeleteJob(id)}
            />
          </div>
        </div>
      </main>
    </div>
  );
}
