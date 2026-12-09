import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { onAuthStateChanged, type Auth, type User } from "firebase/auth";
import { Check, X } from "lucide-react";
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
import { AppHeader } from "./components/AppHeader";
import { AuthGate } from "./components/AuthGate";
import { BalanceDialog, type TopUpChoice } from "./components/BalanceDialog";
import { NewProject } from "./components/NewProject";
import { ProjectsList } from "./components/ProjectsList";
import { StudioInfoDialog } from "./components/StudioInfoDialog";
import { Wordmark } from "./components/ui/Logo";
import { Spinner } from "./components/ui/bits";
import { ProjectWorkspace } from "./components/workspace/ProjectWorkspace";
import { initFirebaseAuth, signOutFirebase } from "./firebase";
import { sendNotification, useTabTitle } from "./lib/attention";
import { STAGE_COPY, hasFinalCut, isWorking } from "./lib/format";
import { routeHash, useRoute } from "./lib/route";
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

/** Where to come back to after paying at Stripe, which returns to the front door. */
const RETURN_KEY = "dubsync:return-to";

function Splash({ children }: { children: React.ReactNode }) {
  return (
    <div className="grid min-h-[100dvh] place-items-center px-6">
      <div className="flex flex-col items-center gap-6 text-center">
        <Wordmark size={30} />
        <div className="max-w-sm text-[14.5px] text-muted">{children}</div>
      </div>
    </div>
  );
}

export default function App() {
  const queryClient = useQueryClient();
  const [route, navigate] = useRoute();

  const [firebaseAuth, setFirebaseAuth] = useState<Auth | null>(null);
  const [firebaseUser, setFirebaseUser] = useState<User | null>(null);
  const [authInitialized, setAuthInitialized] = useState(false);

  const [options, setOptions] = useState<PipelineOptions>(INITIAL_OPTIONS);
  const [defaultsApplied, setDefaultsApplied] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [selectedDuration, setSelectedDuration] = useState<number | null>(null);
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [balanceDialogOpen, setBalanceDialogOpen] = useState(false);
  const [balanceNeedCents, setBalanceNeedCents] = useState(0);
  const [studioInfoOpen, setStudioInfoOpen] = useState(false);
  const [regeneratingSpeaker, setRegeneratingSpeaker] = useState<string | null>(null);

  const activeJobId = route.name === "project" ? route.id : null;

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

  // Coming back from Stripe Checkout: confirm the top-up, then return to where it was started.
  useEffect(() => {
    if (!isAuthorized) return;
    const params = new URLSearchParams(window.location.search);
    const sessionId = params.get("session_id");
    const returning = params.has("balance_added") || params.has("balance_cancelled");
    if (!returning) return;

    let returnTo = "";
    try {
      returnTo = sessionStorage.getItem(RETURN_KEY) ?? "";
      sessionStorage.removeItem(RETURN_KEY);
    } catch {
      /* storage unavailable: land on the default page */
    }
    // Drop the query string and put the address back where the top-up was started.
    const restore = () => {
      window.history.replaceState({}, "", `${window.location.pathname}${returnTo || "#/projects"}`);
      window.dispatchEvent(new Event("hashchange"));
    };

    if (params.get("balance_added") === "1" && sessionId) {
      void verifyBalanceCheckout(sessionId)
        .then((res) => {
          if (res.credited) {
            setNotice(`Balance topped up. You now have ${formatEur(res.balance_cents)}.`);
            void queryClient.invalidateQueries({ queryKey: ["auth-me"] });
          }
        })
        .catch(() => {})
        .finally(restore);
    } else {
      restore();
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
        // Guided review (pause after the script is directed) stays the default.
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

  // The front door: projects if there are any, otherwise straight to a new dubbing.
  useEffect(() => {
    if (!isAuthorized || route.name !== "home" || !jobsQuery.isFetched) return;
    if (/[?&]balance_(added|cancelled)=/.test(window.location.search)) return;
    navigate(jobs.length > 0 ? { name: "projects" } : { name: "new" }, { replace: true });
  }, [isAuthorized, route.name, jobsQuery.isFetched, jobs.length, navigate]);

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

  // Progress notices have done their job once the project comes to rest.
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

  // Good news fades by itself; problems stay until read.
  useEffect(() => {
    if (!notice) return;
    const id = window.setTimeout(() => setNotice(null), 7000);
    return () => window.clearTimeout(id);
  }, [notice]);

  useEffect(() => {
    setActionError(null);
  }, [route.name, activeJobId]);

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

  // The tab says what is going on, so it can be read from another window.
  const waitingOnYou = jobs.filter(
    (j) => j.status === "awaiting_payment" || j.status === "awaiting_review",
  ).length;
  let tabTitle = waitingOnYou > 0 ? `(${waitingOnYou}) DubSync Studio` : "DubSync Studio";
  if (route.name === "project" && activeJob) {
    const stage = activeJob.stages.find((s) => s.status === "running")?.name ?? activeJob.current_stage;
    if (activeJob.status === "running") {
      tabTitle = `${Math.round(activeJob.progress)}% · ${stage ? STAGE_COPY[stage].now : "Dubbing"}`;
    } else if (activeJob.status === "queued") {
      tabTitle = `In the queue · ${activeJob.filename}`;
    } else if (activeJob.status === "awaiting_review") {
      tabTitle = `Ready for your check · ${activeJob.filename}`;
    } else if (activeJob.status === "failed") {
      tabTitle = `Stopped · ${activeJob.filename}`;
    } else if (hasFinalCut(activeJob)) {
      tabTitle = `Dub ready · ${activeJob.filename}`;
    } else {
      tabTitle = `${activeJob.filename} · DubSync Studio`;
    }
  }
  useTabTitle(tabTitle);

  // When a dub stops working (ready for a check, finished or failed), say so wherever the
  // user is: a desktop notification if they asked for one, and a line in the app if they
  // are looking at something else.
  const lastStatusRef = useRef<Map<string, JobRecord["status"]>>(new Map());
  useEffect(() => {
    const last = lastStatusRef.current;
    for (const job of jobs) {
      const before = last.get(job.id);
      last.set(job.id, job.status);
      if (before !== "queued" && before !== "running") continue;
      if (isWorking(job) || job.status === "cancelled") continue;
      const message =
        job.status === "awaiting_review"
          ? "The voice and script are ready for you to check."
          : job.status === "failed"
            ? "The dub stopped before it finished."
            : hasFinalCut(job)
              ? "The dubbed video is ready."
              : "This step is done.";
      const watching = activeJobId === job.id && !document.hidden;
      if (!watching) {
        sendNotification(job.filename, message, `dubsync-${job.id}`, () =>
          navigate({ name: "project", id: job.id }),
        );
        if (activeJobId !== job.id && job.status !== "failed") {
          setNotice(`${job.filename}: ${message}`);
        }
      }
    }
  }, [jobs, activeJobId, navigate]);

  // 5. Mutations: upload, pay, voice sample, plan, run, cancel, delete
  const createMutation = useMutation({
    // `payUpToCents` is the fee the upload button showed. When set, the project is paid from
    // the balance as soon as it exists, as long as the real fee is no higher than that.
    mutationFn: async (_start: { payUpToCents: number | null }) => {
      if (!selectedFile) throw new Error("Choose a video first.");
      setUploadProgress(0);
      return createJob(
        selectedFile,
        options,
        storageBackend,
        (pct) => setUploadProgress(pct),
        selectedDuration,
      );
    },
    onSuccess: (created, start) => {
      setActionError(null);
      setNotice(null);
      setSelectedFile(null);
      setSelectedDuration(null);
      setUploadProgress(null);
      queryClient.setQueryData(["job", created.id], created);
      queryClient.setQueryData<JobRecord[]>(["jobs"], (prev) => [
        created,
        ...(prev ?? []).filter((j) => j.id !== created.id),
      ]);
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
      navigate({ name: "project", id: created.id });
      if (
        start.payUpToCents != null &&
        created.status === "awaiting_payment" &&
        created.price_cents != null &&
        created.price_cents <= start.payUpToCents
      ) {
        checkoutMutation.mutate(created.id);
      }
    },
    onError: (err) => {
      setUploadProgress(null);
      setActionError((err as Error).message || "The project could not be created.");
    },
  });

  const checkoutMutation = useMutation({
    mutationFn: (jobId: string) => checkoutJob(jobId),
    onSuccess: (res) => {
      setActionError(null);
      setNotice(
        res.job?.price_cents
          ? `${formatEur(res.job.price_cents)} paid. ${formatEur(res.balance_cents)} left on your balance.`
          : `Paid. ${formatEur(res.balance_cents)} left on your balance.`,
      );
      if (res.job) {
        queryClient.setQueryData(["job", res.job.id], res.job);
      }
      void queryClient.invalidateQueries({ queryKey: ["auth-me"] });
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
      if (activeJobId) void queryClient.invalidateQueries({ queryKey: ["job", activeJobId] });
    },
    onError: (err, jobId) => {
      const unpaid = jobs.find((j) => j.id === jobId) ?? activeJob;
      if (err instanceof ApiError && err.status === 402 && unpaid) {
        const bal = authMeQuery.data?.balance_cents ?? 0;
        const cost = unpaid.price_cents ?? 100;
        setBalanceNeedCents(Math.max(100, cost - bal));
        setBalanceDialogOpen(true);
        return;
      }
      setActionError((err as Error).message || "The payment did not go through.");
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
      setNotice("New sample ready. Have a listen.");
      queryClient.setQueryData(["job", updated.id], updated);
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
    },
    onError: (err) => {
      setRegeneratingSpeaker(null);
      setActionError((err as Error).message || "The sample could not be recorded.");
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
      setActionError((err as Error).message || "Your changes could not be saved.");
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
      queryClient.setQueryData(["job", updated.id], updated);
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
      // Drop any step from the address so the progress view owns the page.
      navigate({ name: "project", id: updated.id }, { replace: true });
    },
    onError: (err) => {
      setActionError((err as Error).message || "The dubbing could not be started.");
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
      setActionError((err as Error).message || "The dubbing could not be cancelled.");
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (jobId: string) => deleteJob(jobId),
    onSuccess: (_, deletedId) => {
      setActionError(null);
      queryClient.setQueryData<JobRecord[]>(["jobs"], (prev) =>
        (prev ?? []).filter((j) => j.id !== deletedId),
      );
      queryClient.removeQueries({ queryKey: ["job", deletedId] });
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
      if (activeJobId === deletedId) navigate({ name: "projects" }, { replace: true });
      setNotice("Project deleted.");
    },
    onError: (err) => {
      setActionError((err as Error).message || "The project could not be deleted.");
    },
  });

  // Closing the tab in the middle of an upload throws the upload away.
  useEffect(() => {
    if (!createMutation.isPending) return;
    const warn = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = "";
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [createMutation.isPending]);

  const handleTopUp = async (choice: TopUpChoice): Promise<string | void> => {
    try {
      const res = await createBalanceCheckout(choice);
      if (res.checkout_url) {
        try {
          sessionStorage.setItem(RETURN_KEY, routeHash(route));
        } catch {
          /* storage unavailable: Stripe returns to the front door instead */
        }
        window.location.href = res.checkout_url;
      }
    } catch (err) {
      return (err as Error).message || "Checkout could not be opened. Try again.";
    }
  };

  // Still finding out who you are
  if (authConfigQuery.isLoading || !authInitialized) {
    if (authConfigQuery.isError) {
      return (
        <Splash>
          <p className="text-danger">The studio can't be reached right now. Check your connection and reload.</p>
        </Splash>
      );
    }
    return (
      <Splash>
        <span className="inline-flex items-center gap-2.5">
          <Spinner /> Opening the studio
        </span>
      </Splash>
    );
  }

  // Private studio: sign in first
  if (authRequired) {
    if (!firebaseAuth) {
      return (
        <Splash>
          <p className="text-danger">
            Sign-in is switched on for this studio, but its sign-in settings are missing. Ask whoever runs
            it to finish the setup.
          </p>
        </Splash>
      );
    }

    if (!firebaseUser) {
      return <AuthGate auth={firebaseAuth} />;
    }

    if (authMeQuery.isLoading) {
      return (
        <Splash>
          <span className="inline-flex items-center gap-2.5">
            <Spinner /> Checking your access
          </span>
        </Splash>
      );
    }

    if (authMeQuery.isError || !authMeQuery.data?.allowed) {
      const reason = (authMeQuery.error as Error | null)?.message;
      return (
        <AuthGate
          auth={firebaseAuth}
          signedInAs={firebaseUser.email}
          authError={
            reason
              ? `${reason} Sign in with an invited account.`
              : "This account hasn't been invited to the studio. Sign in with one that has."
          }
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

  const openTopUp = (needCents: number) => {
    setBalanceNeedCents(needCents);
    setBalanceDialogOpen(true);
  };

  const backendError =
    (healthQuery.error as Error | null)?.message ??
    (jobsQuery.error as Error | null)?.message ??
    null;

  const languages = defaultsQuery.data?.languages ?? FALLBACK_LANGUAGES;
  const billingEnabled = Boolean(
    authMeQuery.data?.billing_enabled ??
      defaultsQuery.data?.billing_enabled ??
      authConfigQuery.data?.billing_enabled,
  );
  const balanceCents = authMeQuery.data?.balance_cents ?? 500;
  const pricing = authMeQuery.data?.pricing ?? defaultsQuery.data?.pricing ?? FALLBACK_PRICING;
  const topupPacks = authMeQuery.data?.topup_packs ?? defaultsQuery.data?.topup_packs ?? FALLBACK_PACKS;
  const stripeEnabled = Boolean(authMeQuery.data?.stripe_enabled ?? defaultsQuery.data?.stripe_enabled);
  const attentionCount = jobs.filter(
    (j) => j.status === "awaiting_payment" || j.status === "awaiting_review",
  ).length;
  const shownError = actionError ?? (backendError ? `The studio can't be reached. ${backendError}` : null);
  // The comparison player runs edge to edge; everything else keeps a reading width.
  const wide = route.name === "project" && activeJob != null && hasFinalCut(activeJob);

  return (
    <div className="min-h-[100dvh]">
      <AppHeader
        route={route}
        onNavigate={navigate}
        projectCount={jobs.length}
        attentionCount={attentionCount}
        userEmail={firebaseUser?.email ?? null}
        balanceCents={balanceCents}
        billingEnabled={billingEnabled}
        onOpenBalance={() => openTopUp(0)}
        onOpenStudioInfo={() => setStudioInfoOpen(true)}
        onRefresh={handleRefresh}
        onSignOut={firebaseAuth && firebaseUser ? () => void handleSignOut() : undefined}
      />

      {(shownError || notice) && (
        <div className="pointer-events-none fixed inset-x-0 top-3 z-40 flex justify-center px-4 md:top-[76px]">
          {shownError ? (
            <div className="notice notice-error pointer-events-auto max-w-xl" role="alert">
              <span className="min-w-0 flex-1 break-words">{shownError}</span>
              {actionError && (
                <button
                  type="button"
                  className="-my-1 -mr-1.5 grid h-8 w-8 shrink-0 place-items-center rounded-key hover:bg-white/10"
                  aria-label="Dismiss"
                  onClick={() => setActionError(null)}
                >
                  <X size={16} aria-hidden="true" />
                </button>
              )}
            </div>
          ) : (
            <div className="notice pointer-events-auto max-w-xl items-center" role="status">
              <Check size={16} strokeWidth={2.6} className="shrink-0 text-good" aria-hidden="true" />
              <span className="min-w-0 flex-1">{notice}</span>
              <button
                type="button"
                className="-my-1 -mr-1.5 grid h-8 w-8 shrink-0 place-items-center rounded-key text-muted hover:bg-tint hover:text-fg"
                aria-label="Dismiss"
                onClick={() => setNotice(null)}
              >
                <X size={16} aria-hidden="true" />
              </button>
            </div>
          )}
        </div>
      )}

      <main
        className={`mx-auto px-4 pb-24 pt-8 sm:px-8 sm:pt-12 ${wide ? "max-w-[1280px]" : "max-w-page"}`}
      >
        {route.name === "new" && (
          <NewProject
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
            onSubmit={(payUpToCents) => createMutation.mutate({ payUpToCents })}
            onOpenTopUp={openTopUp}
          />
        )}

        {route.name === "projects" && (
          <ProjectsList
            jobs={jobs}
            loading={jobsQuery.isLoading}
            languages={languages}
            onOpen={(job) => navigate({ name: "project", id: job.id })}
            onNew={() => navigate({ name: "new" })}
            onDelete={(id) => deleteMutation.mutate(id)}
          />
        )}

        {route.name === "project" &&
          (activeJob ? (
            <ProjectWorkspace
              key={activeJob.id}
              job={activeJob}
              languages={languages}
              requestedStep={route.step}
              onSelectStep={(step) => navigate({ name: "project", id: activeJob.id, step })}
              onBack={() => navigate({ name: "projects" })}
              balanceCents={balanceCents}
              pricing={pricing}
              paying={checkoutMutation.isPending}
              saving={savePlanMutation.isPending}
              running={runStagesMutation.isPending}
              cancelling={cancelMutation.isPending}
              regeneratingSpeaker={regeneratingSpeaker}
              onPayWithBalance={() => checkoutMutation.mutate(activeJob.id)}
              onOpenTopUp={openTopUp}
              onSavePlan={async (payload) => {
                await savePlanMutation.mutateAsync({ jobId: activeJob.id, ...payload });
              }}
              onRegenerateVoice={async (payload) => {
                await voicePreviewMutation.mutateAsync({ jobId: activeJob.id, ...payload });
              }}
              onRunFrom={async (startFrom, stopAfter) => {
                await runStagesMutation.mutateAsync({ jobId: activeJob.id, startFrom, stopAfter });
              }}
              onCancel={() => cancelMutation.mutate(activeJob.id)}
              onDelete={() => deleteMutation.mutate(activeJob.id)}
            />
          ) : activeJobQuery.isError ? (
            <div className="mx-auto max-w-md py-16 text-center">
              <p className="display text-[26px]">This project isn't here</p>
              <p className="mt-2 text-muted">It may have been deleted, or the link is wrong.</p>
              <button type="button" className="btn btn-primary mt-6" onClick={() => navigate({ name: "projects" })}>
                Go to projects
              </button>
            </div>
          ) : (
            <p className="flex items-center justify-center gap-2.5 py-24 text-muted">
              <Spinner /> Opening the project
            </p>
          ))}

        {route.name === "home" && (
          <p className="flex items-center justify-center gap-2.5 py-24 text-muted">
            <Spinner /> Loading your projects
          </p>
        )}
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

      <StudioInfoDialog
        open={studioInfoOpen}
        onClose={() => setStudioInfoOpen(false)}
        health={healthQuery.data ?? null}
        backendError={backendError}
        defaults={defaultsQuery.data ?? null}
        pricing={pricing}
        billingEnabled={billingEnabled}
      />
    </div>
  );
}
