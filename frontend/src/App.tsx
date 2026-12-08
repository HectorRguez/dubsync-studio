import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { onAuthStateChanged, type Auth, type User } from "firebase/auth";
import { AlertCircle, CheckCircle2, Loader2 } from "lucide-react";
import {
  ApiError,
  cancelJob,
  checkoutJob,
  createBalanceCheckout,
  createJob,
  deleteJob,
  fetchAuthConfig,
  fetchAuthMe,
  fetchConfigDefaults,
  fetchHealth,
  formatEur,
  getJob,
  listJobs,
  regenerateVoicePreview,
  runJobStages,
  updateJobPlan,
  verifyBalanceCheckout,
} from "./api";
import { AuthGate } from "./components/AuthGate";
import { BalanceDialog, type TopUpChoice } from "./components/BalanceDialog";
import { ComparisonPlayer } from "./components/ComparisonPlayer";
import { DirectorPlanEditor } from "./components/DirectorPlanEditor";
import { JobHistoryPanel } from "./components/JobHistoryPanel";
import { PaymentGateCard } from "./components/PaymentGateCard";
import { PipelineConfigDrawer } from "./components/PipelineConfigDrawer";
import { ProgressStepper } from "./components/ProgressStepper";
import { TopBar } from "./components/TopBar";
import { UploadCard } from "./components/UploadCard";
import { initFirebaseAuth, signOutFirebase } from "./firebase";
import type {
  JobRecord,
  LanguageOption,
  PipelineOptions,
  PricingModelInfo,
  SpeechSegment,
  StageName,
  TopUpPackInfo,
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

const FALLBACK_PRICING: PricingModelInfo = {
  price_per_minute_cents: 100,
  interval_minutes: 1,
  min_topup_cents: 500,
  max_topup_cents: 10000,
  welcome_bonus_cents: 500,
  currency: "eur",
};

const FALLBACK_PACKS: TopUpPackInfo[] = [
  { id: "topup_5", label: "€5 (~5 min)", amount_cents: 500, price_cents: 500, estimated_minutes: 5, currency: "eur" },
  { id: "topup_15", label: "€15 (~15 min)", amount_cents: 1500, price_cents: 1500, estimated_minutes: 15, currency: "eur" },
  { id: "topup_50", label: "€50 (~50 min)", amount_cents: 5000, price_cents: 5000, estimated_minutes: 50, currency: "eur" },
];

const INITIAL_OPTIONS: PipelineOptions = {
  source_lang: "en",
  target_lang: "es",
  accent: "Spain (Castilian Madrid)",
  accent_style_prompt: "",
  multi_speaker: false,
  mix_room_tone: true,
  target_lufs: -16.0,
  enable_subtitles: true,
  burn_subtitles: false,
  start_from_stage: "stems",
  stop_after_stage: "director",
  segments_override: null,
};

export default function App() {
  const queryClient = useQueryClient();

  const [firebaseAuth, setFirebaseAuth] = useState<Auth | null>(null);
  const [firebaseUser, setFirebaseUser] = useState<User | null>(null);
  const [authInitialized, setAuthInitialized] = useState(false);

  const [options, setOptions] = useState<PipelineOptions>(INITIAL_OPTIONS);
  const [defaultsApplied, setDefaultsApplied] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [selectedDuration, setSelectedDuration] = useState<number | null>(null);
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [balanceDialogOpen, setBalanceDialogOpen] = useState(false);
  const [balanceNeedCents, setBalanceNeedCents] = useState(0);
  const [regeneratingSpeaker, setRegeneratingSpeaker] = useState<string | null>(null);

  // 1. Discover auth & billing configuration
  const authConfigQuery = useQuery({
    queryKey: ["auth-config"],
    queryFn: fetchAuthConfig,
    staleTime: Infinity,
    retry: 2,
  });

  const authRequired = Boolean(authConfigQuery.data?.auth_required);
  const storageBackend = authConfigQuery.data?.storage_backend ?? "local";

  // 2. Initialize Firebase Auth listener when required
  useEffect(() => {
    if (!authConfigQuery.data) return;
    if (!authConfigQuery.data.auth_required) {
      setAuthInitialized(true);
      return;
    }
    const auth = initFirebaseAuth(authConfigQuery.data.firebase);
    setFirebaseAuth(auth);
    if (!auth) {
      setAuthInitialized(true);
      return;
    }
    const unsub = onAuthStateChanged(auth, (user) => {
      setFirebaseUser(user);
      setAuthInitialized(true);
      if (user) {
        void queryClient.invalidateQueries({ queryKey: ["auth-me"] });
        void queryClient.invalidateQueries({ queryKey: ["jobs"] });
      }
    });
    return unsub;
  }, [authConfigQuery.data, queryClient]);

  // 3. Load authenticated profile + EUR balance
  const authMeQuery = useQuery({
    queryKey: ["auth-me", firebaseUser?.uid ?? "local"],
    queryFn: fetchAuthMe,
    enabled: authInitialized && (!authRequired || Boolean(firebaseUser)),
    retry: false,
    staleTime: 15_000,
  });

  const isAuthorized =
    authConfigQuery.isSuccess &&
    authInitialized &&
    (!authRequired || Boolean(firebaseUser && authMeQuery.data?.allowed));

  // Verify returning Stripe Checkout top-up session from URL query params
  useEffect(() => {
    if (!isAuthorized) return;
    const params = new URLSearchParams(window.location.search);
    const sessionId = params.get("session_id");
    if (params.get("balance_added") === "1" && sessionId) {
      void verifyBalanceCheckout(sessionId)
        .then((res) => {
          if (res.credited) {
            setNotice(`Balance updated! Available studio balance: ${formatEur(res.balance_cents)}.`);
            void queryClient.invalidateQueries({ queryKey: ["auth-me"] });
          }
        })
        .catch(() => {})
        .finally(() => {
          window.history.replaceState({}, "", window.location.pathname);
        });
    }
  }, [isAuthorized, queryClient]);

  // 4. Core TanStack Query data loaders
  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: fetchHealth,
    refetchInterval: 30_000,
  });

  const defaultsQuery = useQuery({
    queryKey: ["defaults"],
    queryFn: fetchConfigDefaults,
    enabled: isAuthorized,
    staleTime: 60_000,
  });

  useEffect(() => {
    if (defaultsQuery.data && !defaultsApplied) {
      setOptions((prev) => ({
        ...defaultsQuery.data.default_options,
        ...prev,
        // Keep Guided Review (stop_after_stage: "director") as the default UX
        stop_after_stage: prev.stop_after_stage ?? "director",
      }));
      setDefaultsApplied(true);
    }
  }, [defaultsQuery.data, defaultsApplied]);

  const jobsQuery = useQuery({
    queryKey: ["jobs"],
    queryFn: listJobs,
    enabled: isAuthorized,
    refetchInterval: (query) => {
      const list = query.state.data;
      const anyActive = list?.some((j) => j.status === "running" || j.status === "queued");
      return anyActive ? 2500 : 15000;
    },
  });

  const jobs = jobsQuery.data ?? [];

  useEffect(() => {
    if (!activeJobId && jobs.length > 0) {
      setActiveJobId(jobs[0].id);
    }
  }, [activeJobId, jobs]);

  const activeJobQuery = useQuery({
    queryKey: ["job", activeJobId],
    queryFn: () => getJob(activeJobId!),
    enabled: isAuthorized && Boolean(activeJobId),
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      return status === "running" || status === "queued" ? 1800 : false;
    },
  });

  const activeJob: JobRecord | null =
    activeJobQuery.data ?? jobs.find((j) => j.id === activeJobId) ?? null;

  // Clear transient progress notices once the active job reaches a resting state
  useEffect(() => {
    if (!activeJob) return;
    if (
      activeJob.status === "completed" ||
      activeJob.status === "failed" ||
      activeJob.status === "awaiting_review"
    ) {
      setNotice(null);
    }
  }, [activeJob?.id, activeJob?.status]);

  useEffect(() => {
    if (!activeJobQuery.data) return;
    const fresh = activeJobQuery.data;
    queryClient.setQueryData<JobRecord[]>(["jobs"], (prev) => {
      if (!prev) return [fresh];
      const idx = prev.findIndex((j) => j.id === fresh.id);
      if (idx === -1) return [fresh, ...prev];
      if (prev[idx].updated_at === fresh.updated_at && prev[idx].status === fresh.status) {
        return prev;
      }
      const next = [...prev];
      next[idx] = fresh;
      return next;
    });
  }, [activeJobQuery.data, queryClient]);

  // 5. TanStack Mutations for Upload, Per-Minute Payment, Voice Preview, Script Approval & Processing
  const createMutation = useMutation({
    mutationFn: async () => {
      if (!selectedFile) throw new Error("Select a video file first.");
      setUploadProgress(0);
      return createJob(
        selectedFile,
        options,
        storageBackend,
        (pct) => setUploadProgress(pct),
        selectedDuration,
      );
    },
    onSuccess: (created) => {
      setActionError(null);
      setNotice(
        created.status === "awaiting_payment"
          ? `Uploaded ${created.filename}. Confirm the ${formatEur(created.price_cents ?? 100)} fee below to start Step 1 (Voice & Script).`
          : null,
      );
      setSelectedFile(null);
      setSelectedDuration(null);
      setUploadProgress(null);
      setActiveJobId(created.id);
      queryClient.setQueryData(["job", created.id], created);
      queryClient.setQueryData<JobRecord[]>(["jobs"], (prev) => [
        created,
        ...(prev ?? []).filter((j) => j.id !== created.id),
      ]);
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
    },
    onError: (err) => {
      setUploadProgress(null);
      setActionError((err as Error).message || "Failed to create dubbing project");
    },
  });

  const checkoutMutation = useMutation({
    mutationFn: (jobId: string) => checkoutJob(jobId),
    onSuccess: (res) => {
      setActionError(null);
      setNotice(
        `Payment confirmed! Remaining balance: ${formatEur(res.balance_cents)}. Running audio separation, script direction, and voice audition previews...`,
      );
      if (res.job) {
        queryClient.setQueryData(["job", res.job.id], res.job);
      }
      void queryClient.invalidateQueries({ queryKey: ["auth-me"] });
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
    },
    onError: (err) => {
      if (err instanceof ApiError && err.status === 402 && activeJob) {
        const bal = authMeQuery.data?.balance_cents ?? 0;
        const cost = activeJob.price_cents ?? 100;
        setBalanceNeedCents(Math.max(100, cost - bal));
        setBalanceDialogOpen(true);
      }
      setActionError((err as Error).message || "Payment failed");
    },
  });

  const voicePreviewMutation = useMutation({
    mutationFn: async ({
      jobId,
      speaker_id,
      casting_prompt,
      sample_text,
    }: {
      jobId: string;
      speaker_id: string;
      casting_prompt: string;
      sample_text?: string;
    }) => {
      setRegeneratingSpeaker(speaker_id);
      return regenerateVoicePreview(jobId, { speaker_id, casting_prompt, sample_text });
    },
    onSuccess: (updated) => {
      setActionError(null);
      setRegeneratingSpeaker(null);
      setNotice("New voice audition sample generated! Listen to it below.");
      queryClient.setQueryData(["job", updated.id], updated);
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
    },
    onError: (err) => {
      setRegeneratingSpeaker(null);
      setActionError((err as Error).message || "Failed to regenerate voice preview");
    },
  });

  const savePlanMutation = useMutation({
    mutationFn: async ({
      jobId,
      segments,
      speaker_casting,
      voice_approved,
      script_approved,
    }: {
      jobId: string;
      segments?: SpeechSegment[];
      speaker_casting?: Record<string, string>;
      voice_approved?: boolean;
      script_approved?: boolean;
    }) => updateJobPlan(jobId, { segments, speaker_casting, voice_approved, script_approved }),
    onSuccess: (updated) => {
      setActionError(null);
      queryClient.setQueryData(["job", updated.id], updated);
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
    },
    onError: (err) => {
      setActionError((err as Error).message || "Failed to save director plan");
    },
  });

  const runStagesMutation = useMutation({
    mutationFn: async ({
      jobId,
      startFrom,
      stopAfter,
    }: {
      jobId: string;
      startFrom: StageName;
      stopAfter: StageName | null;
    }) => runJobStages(jobId, startFrom, stopAfter),
    onSuccess: (updated) => {
      setActionError(null);
      setNotice("Processing launched! Tracking live progress across audio mastering & TBDub lip-sync.");
      queryClient.setQueryData(["job", updated.id], updated);
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
    },
    onError: (err) => {
      setActionError((err as Error).message || "Failed to dispatch pipeline stage");
    },
  });

  const cancelMutation = useMutation({
    mutationFn: (jobId: string) => cancelJob(jobId),
    onSuccess: (updated) => {
      setActionError(null);
      queryClient.setQueryData(["job", updated.id], updated);
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
    },
    onError: (err) => {
      setActionError((err as Error).message || "Failed to cancel job");
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (jobId: string) => deleteJob(jobId),
    onSuccess: (_, deletedId) => {
      setActionError(null);
      queryClient.setQueryData<JobRecord[]>(["jobs"], (prev) => {
        const remaining = (prev ?? []).filter((j) => j.id !== deletedId);
        if (activeJobId === deletedId) {
          setActiveJobId(remaining[0]?.id ?? null);
        }
        return remaining;
      });
      queryClient.removeQueries({ queryKey: ["job", deletedId] });
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
    },
    onError: (err) => {
      setActionError((err as Error).message || "Failed to delete job");
    },
  });

  const handleTopUp = async (choice: TopUpChoice): Promise<string | void> => {
    try {
      const res = await createBalanceCheckout(choice);
      if (res.checkout_url) {
        window.location.href = res.checkout_url;
      }
    } catch (err) {
      return (err as Error).message || "Could not start Stripe Checkout.";
    }
  };

  // Loading gate while discovering Firebase auth configuration
  if (authConfigQuery.isLoading || !authInitialized) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-studio-bg text-slate-300">
        <div className="flex items-center gap-2.5 text-sm">
          <Loader2 className="h-4 w-4 animate-spin text-indigo-400" />
          Connecting to DubSync Studio...
        </div>
      </div>
    );
  }

  // Private Firebase Auth Gate
  if (authRequired) {
    if (!firebaseAuth) {
      return (
        <div className="flex min-h-screen items-center justify-center bg-studio-bg px-4 text-rose-200">
          <div className="studio-card max-w-md p-6 text-xs">
            Firebase Authentication is enabled on the backend, but Firebase Web SDK configuration
            is missing.
          </div>
        </div>
      );
    }

    if (!firebaseUser) {
      return <AuthGate auth={firebaseAuth} />;
    }

    if (authMeQuery.isLoading) {
      return (
        <div className="flex min-h-screen items-center justify-center bg-studio-bg text-slate-300">
          <div className="flex items-center gap-2.5 text-sm">
            <Loader2 className="h-4 w-4 animate-spin text-indigo-400" />
            Verifying private workspace access...
          </div>
        </div>
      );
    }

    if (authMeQuery.isError || !authMeQuery.data?.allowed) {
      const msg = (authMeQuery.error as Error | null)?.message ?? "Account not allowlisted.";
      return (
        <AuthGate
          auth={firebaseAuth}
          authError={`${msg} Signed in as ${firebaseUser.email ?? "unknown"}. Sign in with an allowlisted email.`}
        />
      );
    }
  }

  const handleChangeOptions = (patch: Partial<PipelineOptions>) => {
    setOptions((prev) => ({ ...prev, ...patch }));
  };

  const handleRefresh = () => {
    void queryClient.invalidateQueries({ queryKey: ["health"] });
    void queryClient.invalidateQueries({ queryKey: ["auth-me"] });
    void queryClient.invalidateQueries({ queryKey: ["defaults"] });
    void queryClient.invalidateQueries({ queryKey: ["jobs"] });
    if (activeJobId) {
      void queryClient.invalidateQueries({ queryKey: ["job", activeJobId] });
    }
  };

  const handleSignOut = async () => {
    if (firebaseAuth) {
      await signOutFirebase(firebaseAuth);
      queryClient.clear();
    }
  };

  const backendError =
    (healthQuery.error as Error | null)?.message ??
    (jobsQuery.error as Error | null)?.message ??
    null;

  const languages = defaultsQuery.data?.languages ?? FALLBACK_LANGUAGES;
  const mockMode = Boolean(healthQuery.data?.mock_pipeline ?? defaultsQuery.data?.mock_pipeline);
  const billingEnabled = Boolean(
    authMeQuery.data?.billing_enabled ??
      defaultsQuery.data?.billing_enabled ??
      authConfigQuery.data?.billing_enabled,
  );
  const balanceCents = authMeQuery.data?.balance_cents ?? 500;
  const pricing = authMeQuery.data?.pricing ?? defaultsQuery.data?.pricing ?? FALLBACK_PRICING;
  const topupPacks = authMeQuery.data?.topup_packs ?? defaultsQuery.data?.topup_packs ?? FALLBACK_PACKS;
  const stripeEnabled = Boolean(authMeQuery.data?.stripe_enabled ?? defaultsQuery.data?.stripe_enabled);
  const busyJobAction =
    cancelMutation.isPending ||
    runStagesMutation.isPending ||
    savePlanMutation.isPending ||
    checkoutMutation.isPending;

  return (
    <div className="min-h-screen bg-studio-bg text-slate-100">
      <TopBar
        health={healthQuery.data ?? null}
        backendError={backendError}
        userEmail={firebaseUser?.email ?? null}
        balanceCents={balanceCents}
        billingEnabled={billingEnabled}
        onOpenBalance={() => {
          setBalanceNeedCents(0);
          setBalanceDialogOpen(true);
        }}
        onRefresh={handleRefresh}
        onSignOut={firebaseAuth && firebaseUser ? () => void handleSignOut() : undefined}
      />

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {(backendError || actionError) && (
          <div className="mb-5 flex items-center gap-2.5 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
            <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
            <span>{actionError ?? `Backend connection error: ${backendError}`}</span>
          </div>
        )}

        {notice && !actionError && (
          <div className="mb-5 flex items-center justify-between gap-2.5 rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-200">
            <div className="flex items-center gap-2">
              <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
              <span>{notice}</span>
            </div>
            <button
              type="button"
              onClick={() => setNotice(null)}
              className="text-[11px] text-emerald-300/80 hover:text-white"
            >
              Dismiss
            </button>
          </div>
        )}

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="space-y-5 lg:col-span-8 xl:col-span-9">
            <UploadCard
              languages={languages}
              options={options}
              onChangeOptions={handleChangeOptions}
              selectedFile={selectedFile}
              selectedDuration={selectedDuration}
              onSelectFile={(f, d) => {
                setSelectedFile(f);
                setSelectedDuration(d);
              }}
              billingEnabled={billingEnabled}
              balanceCents={balanceCents}
              pricing={pricing}
              submitting={createMutation.isPending}
              uploadProgress={uploadProgress}
              onSubmit={() => createMutation.mutate()}
            />

            <PipelineConfigDrawer
              defaults={defaultsQuery.data ?? null}
              options={options}
              onChangeOptions={handleChangeOptions}
              mockMode={mockMode}
            />

            {activeJob && activeJob.status === "awaiting_payment" && (
              <PaymentGateCard
                job={activeJob}
                balanceCents={balanceCents}
                pricing={pricing}
                paying={checkoutMutation.isPending}
                onPayWithBalance={() => checkoutMutation.mutate(activeJob.id)}
                onOpenTopUp={(need) => {
                  setBalanceNeedCents(need);
                  setBalanceDialogOpen(true);
                }}
              />
            )}

            {activeJob && (
              <ProgressStepper
                job={activeJob}
                busyAction={busyJobAction}
                onCancel={() => cancelMutation.mutate(activeJob.id)}
                onRunFrom={(stage) =>
                  runStagesMutation.mutate({
                    jobId: activeJob.id,
                    startFrom: stage,
                    stopAfter: null,
                  })
                }
              />
            )}

            {activeJob && activeJob.segments.length > 0 && (
              <DirectorPlanEditor
                job={activeJob}
                saving={savePlanMutation.isPending}
                running={runStagesMutation.isPending}
                regeneratingSpeaker={regeneratingSpeaker}
                onSavePlan={async (payload) => {
                  await savePlanMutation.mutateAsync({
                    jobId: activeJob.id,
                    ...payload,
                  });
                }}
                onRegenerateVoice={async (payload) => {
                  await voicePreviewMutation.mutateAsync({
                    jobId: activeJob.id,
                    ...payload,
                  });
                }}
                onRunFrom={async (startFrom, stopAfter) => {
                  await runStagesMutation.mutateAsync({
                    jobId: activeJob.id,
                    startFrom,
                    stopAfter,
                  });
                }}
              />
            )}

            {activeJob && Boolean(activeJob.artifacts["final_dubbed.mp4"]) && (
              <ComparisonPlayer job={activeJob} />
            )}
          </div>

          <div className="lg:col-span-4 xl:col-span-3">
            <JobHistoryPanel
              jobs={jobs}
              activeJobId={activeJobId}
              onSelect={(job) => {
                setActionError(null);
                setActiveJobId(job.id);
              }}
              onDelete={(id) => deleteMutation.mutate(id)}
            />
          </div>
        </div>
      </main>

      <BalanceDialog
        open={balanceDialogOpen}
        onClose={() => setBalanceDialogOpen(false)}
        balanceCents={balanceCents}
        needCents={balanceNeedCents}
        pricing={pricing}
        packs={topupPacks}
        stripeEnabled={stripeEnabled}
        onTopUp={handleTopUp}
      />
    </div>
  );
}
