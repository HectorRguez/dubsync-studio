import { useEffect, useState, type FormEvent } from "react";
import type { Auth } from "firebase/auth";
import { ArrowLeft } from "lucide-react";
import { requestPasswordReset, signInEmail, signOutFirebase } from "../firebase";
import { Wordmark } from "./ui/Logo";
import { Spinner } from "./ui/bits";

interface AuthGateProps {
  auth: Auth;
  /** Set when someone is signed in but their account is not on the guest list. */
  authError?: string | null;
  signedInAs?: string | null;
}

/** Firebase speaks in codes; people do not. */
function explain(err: unknown, fallback: string): string {
  const code = (err as { code?: string } | null)?.code ?? "";
  switch (code) {
    case "auth/invalid-credential":
    case "auth/wrong-password":
    case "auth/user-not-found":
      return "That email and password don't match. Check them and try again.";
    case "auth/invalid-email":
      return "That doesn't look like an email address.";
    case "auth/too-many-requests":
      return "Too many attempts. Wait a few minutes, or reset your password.";
    case "auth/network-request-failed":
      return "No connection. Check your network and try again.";
    case "auth/user-disabled":
      return "This account has been switched off.";
    default:
      return (err as Error | null)?.message || fallback;
  }
}

/** The same line, in the languages it could be dubbed into. */
const TAKES = [
  { lang: "Spanish", line: "Abrimos mañana a las nueve." },
  { lang: "French", line: "Nous ouvrons demain à neuf heures." },
  { lang: "German", line: "Wir öffnen morgen um neun." },
  { lang: "Japanese", line: "明日の九時に開店します。" },
];

function ScreeningRoom() {
  const [take, setTake] = useState(0);

  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const id = window.setInterval(() => setTake((t) => (t + 1) % TAKES.length), 3200);
    return () => window.clearInterval(id);
  }, []);

  const current = TAKES[take];

  return (
    <div className="relative hidden flex-col justify-between overflow-hidden bg-screen p-12 text-screen-text lg:flex xl:p-16">
      {/* Projector light falling across the room. */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0"
        style={{
          background:
            "radial-gradient(90% 60% at 70% 38%, #6366f133, #0000 70%), radial-gradient(60% 40% at 30% 70%, #818cf814, #0000 70%)",
        }}
      />
      <p className="relative max-w-[30ch] text-[15px] text-screen-muted">
        Upload a video. Check the voice, check the script, and get it back dubbed and lip-synced.
      </p>

      <figure className="relative my-10" aria-label="An example of a dubbed line">
        <div className="figure mb-5 flex items-center gap-3 text-[13px] text-screen-muted">
          <span>0:12.4</span>
          <span className="h-px w-8 bg-screen-line" />
          <span className="font-sans font-semibold text-screen-text">Marta</span>
        </div>
        <p className="spoken text-[22px] text-screen-muted">We open tomorrow at nine.</p>
        <p
          key={current.lang}
          className="display mt-3 text-[clamp(34px,3.6vw,54px)] text-accent-text"
          style={{ animation: "subtitle-in 420ms ease-out", minHeight: "2.2em", textWrap: "balance" }}
          lang={current.lang === "Japanese" ? "ja" : undefined}
        >
          {current.line}
        </p>
        <figcaption className="mt-6 text-[13.5px] text-screen-muted">
          English to <span className="font-semibold text-screen-text">{current.lang}</span>, timed to the
          original line.
        </figcaption>
      </figure>

      <div className="relative flex items-center gap-3 text-[13px] text-screen-muted">
        <span className="h-2 w-2 rounded-full bg-accent" />
        Nothing is rendered until you approve the voice and the script.
      </div>
    </div>
  );
}

export function AuthGate({ auth, authError, signedInAs }: AuthGateProps) {
  const [mode, setMode] = useState<"sign-in" | "reset">("sign-in");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<string | null>(null);

  const handleSignIn = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    setInfo(null);
    try {
      await signInEmail(auth, email, password);
    } catch (err) {
      setError(explain(err, "Sign-in failed. Try again."));
    } finally {
      setBusy(false);
    }
  };

  const handleReset = async (e: FormEvent) => {
    e.preventDefault();
    if (!email.trim()) {
      setError("Enter your email so we know where to send the link.");
      return;
    }
    setBusy(true);
    setError(null);
    setInfo(null);
    try {
      await requestPasswordReset(auth, email);
      setInfo(`A reset link is on its way to ${email.trim()}.`);
      setMode("sign-in");
    } catch (err) {
      setError(explain(err, "The reset link could not be sent."));
    } finally {
      setBusy(false);
    }
  };

  const switchMode = (next: "sign-in" | "reset") => {
    setMode(next);
    setError(null);
    setInfo(null);
  };

  const shownError = error ?? authError ?? null;

  return (
    <div className="grid min-h-[100dvh] lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
      <div className="flex flex-col px-6 py-7 sm:px-10">
        <Wordmark />

        <main className="mx-auto flex w-full max-w-[380px] flex-1 flex-col justify-center py-12">
          {mode === "sign-in" ? (
            <>
              <h1 className="display text-[32px] sm:text-[38px]">Sign in to the studio</h1>
              <p className="mt-3 text-muted">This is a private workspace, open to invited accounts.</p>

              {shownError && (
                <p className="notice notice-error mt-6" role="alert">
                  {shownError}
                </p>
              )}
              {info && (
                <p className="notice mt-6" role="status">
                  {info}
                </p>
              )}

              <form onSubmit={(e) => void handleSignIn(e)} className="mt-7 space-y-4">
                <div>
                  <label htmlFor="auth-email" className="field-label">
                    Email
                  </label>
                  <input
                    id="auth-email"
                    type="email"
                    required
                    autoComplete="email"
                    className="input"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                  />
                </div>
                <div>
                  <div className="mb-1.5 flex items-baseline justify-between">
                    <label htmlFor="auth-password" className="text-[13px] font-semibold">
                      Password
                    </label>
                    <button
                      type="button"
                      className="text-[13px] font-semibold text-muted underline decoration-line-strong underline-offset-4 hover:text-fg"
                      onClick={() => switchMode("reset")}
                    >
                      Forgot it?
                    </button>
                  </div>
                  <input
                    id="auth-password"
                    type="password"
                    required
                    autoComplete="current-password"
                    className="input"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                  />
                </div>
                <button type="submit" disabled={busy} className="btn btn-primary btn-lg btn-wide !mt-6">
                  {busy && <Spinner />}
                  {busy ? "Signing in" : "Sign in"}
                </button>
              </form>

              {signedInAs && (
                <p className="mt-6 text-[13.5px] text-muted">
                  Signed in as {signedInAs}.{" "}
                  <button type="button" className="link" onClick={() => void signOutFirebase(auth)}>
                    Sign out
                  </button>
                </p>
              )}
            </>
          ) : (
            <>
              <button
                type="button"
                className="mb-6 inline-flex items-center gap-1.5 self-start text-[13.5px] font-semibold text-muted hover:text-fg"
                onClick={() => switchMode("sign-in")}
              >
                <ArrowLeft size={15} aria-hidden="true" />
                Back to sign in
              </button>
              <h1 className="display text-[32px] sm:text-[38px]">Reset your password</h1>
              <p className="mt-3 text-muted">
                Enter the email you sign in with and we'll send a link to choose a new one.
              </p>

              {error && (
                <p className="notice notice-error mt-6" role="alert">
                  {error}
                </p>
              )}

              <form onSubmit={(e) => void handleReset(e)} className="mt-7 space-y-4">
                <div>
                  <label htmlFor="reset-email" className="field-label">
                    Email
                  </label>
                  <input
                    id="reset-email"
                    type="email"
                    required
                    autoComplete="email"
                    className="input"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                  />
                </div>
                <button type="submit" disabled={busy} className="btn btn-primary btn-lg btn-wide !mt-6">
                  {busy && <Spinner />}
                  {busy ? "Sending" : "Send reset link"}
                </button>
              </form>
            </>
          )}
        </main>
      </div>

      <ScreeningRoom />
    </div>
  );
}
