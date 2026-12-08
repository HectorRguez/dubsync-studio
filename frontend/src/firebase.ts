import { initializeApp, getApps, type FirebaseApp } from "firebase/app";
import {
  getAuth,
  onAuthStateChanged,
  signInWithEmailAndPassword,
  sendPasswordResetEmail,
  signOut,
  type Auth,
  type User,
} from "firebase/auth";
import type { AuthConfigResponse } from "./types";

let appInstance: FirebaseApp | null = null;
let authInstance: Auth | null = null;

export function initFirebaseAuth(cfg: AuthConfigResponse["firebase"]): Auth | null {
  if (!cfg.apiKey || !cfg.projectId || !cfg.appId) {
    return null;
  }
  if (!appInstance) {
    const existing = getApps();
    appInstance = existing.length > 0 ? existing[0] : initializeApp(cfg);
    authInstance = getAuth(appInstance);
  }
  return authInstance;
}

export function getFirebaseAuth(): Auth | null {
  return authInstance;
}

export async function getFreshIdToken(): Promise<string | null> {
  if (!authInstance?.currentUser) return null;
  try {
    return await authInstance.currentUser.getIdToken();
  } catch {
    return null;
  }
}

export function subscribeAuthState(
  auth: Auth,
  cb: (user: User | null) => void,
): () => void {
  return onAuthStateChanged(auth, cb);
}

export async function signInEmail(auth: Auth, email: string, password: string): Promise<User> {
  const cred = await signInWithEmailAndPassword(auth, email.trim(), password);
  return cred.user;
}

export async function requestPasswordReset(auth: Auth, email: string): Promise<void> {
  await sendPasswordResetEmail(auth, email.trim());
}

export async function signOutFirebase(auth: Auth): Promise<void> {
  await signOut(auth);
}
