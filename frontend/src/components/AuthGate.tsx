import { useState } from "react";
import type { Auth } from "firebase/auth";
import { Lock, Mail, Radio, ShieldCheck } from "lucide-react";
import { requestPasswordReset, signInEmail } from "../firebase";

interface AuthGateProps {
  auth: Auth;
  authError?: string | null;
}

export function AuthGate({ auth, authError }: AuthGateProps) {
  const [email, setEmail] = useState("hectorrodriguezrodriguez52@gmail.com");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    setInfo(null);
    try {
      await signInEmail(auth, email, password);
    } catch (err) {
      setError((err as Error).message || "Sign-in failed");
    } finally {
      setBusy(false);
    }
  };

  const handleReset = async () => {
    if (!email.trim()) {
      setError("Enter your email first to receive a password reset link.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await requestPasswordReset(auth, email);
      setInfo(`Password reset email sent to ${email.trim()}.`);
    } catch (err) {
      setError((err as Error).message || "Failed to send reset link");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex min-h-screen items-center justify-center bg-studio-bg px-4 text-slate-100">
      <div className="studio-card w-full max-w-md p-7 space-y-5">
        <div className="flex items-center gap-3">
          <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-violet-600 shadow-lg shadow-indigo-500/25">
            <Radio className="h-6 w-6 text-white" />
          </div>
          <div>
            <h1 className="text-lg font-semibold text-white">DubSync Studio</h1>
            <p className="text-xs text-slate-400">
              Private Serverless GCP + L4 C++20 Dubbing Console
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 rounded-lg border border-emerald-500/25 bg-emerald-500/5 px-3 py-2 text-xs text-emerald-200">
          <ShieldCheck className="h-4 w-4 shrink-0 text-emerald-400" />
          <span>Access restricted to allowlisted Firebase accounts.</span>
        </div>

        {(error || authError) && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
            {error ?? authError}
          </div>
        )}
        {info && (
          <div className="rounded-lg border border-indigo-500/40 bg-indigo-500/10 px-3 py-2 text-xs text-indigo-200">
            {info}
          </div>
        )}

        <form onSubmit={(e) => void handleSubmit(e)} className="space-y-3.5">
          <div>
            <label className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-slate-300">
              <Mail className="h-3.5 w-3.5 text-slate-400" />
              Email
            </label>
            <input
              type="email"
              required
              autoComplete="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-sm text-white outline-none focus:border-indigo-500"
            />
          </div>

          <div>
            <label className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-slate-300">
              <Lock className="h-3.5 w-3.5 text-slate-400" />
              Password
            </label>
            <input
              type="password"
              required
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full rounded-lg border border-studio-border bg-studio-bg px-3 py-2 text-sm text-white outline-none focus:border-indigo-500"
            />
          </div>

          <button
            type="submit"
            disabled={busy}
            className="w-full rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-600/25 transition hover:bg-indigo-500 disabled:opacity-50"
          >
            {busy ? "Signing in..." : "Sign in to DubSync Studio"}
          </button>
        </form>

        <div className="flex items-center justify-between pt-1 text-xs text-slate-500">
          <span>Zero-PyTorch C++20/CUDA on Cloud Run L4</span>
          <button
            type="button"
            disabled={busy}
            onClick={() => void handleReset()}
            className="text-indigo-400 hover:text-indigo-300"
          >
            Reset password
          </button>
        </div>
      </div>
    </div>
  );
}
