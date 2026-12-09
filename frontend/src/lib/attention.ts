import { useEffect, useState } from "react";

/** Ways to reach someone who has left the tab while a dub renders: the tab title and a desktop notification. */

const PREF_KEY = "dubsync:notify";

export type NotifyState = "unsupported" | "off" | "on" | "blocked";

function supported(): boolean {
  return typeof window !== "undefined" && "Notification" in window;
}

function readPref(): boolean {
  try {
    return window.localStorage.getItem(PREF_KEY) === "on";
  } catch {
    return false;
  }
}

function writePref(on: boolean) {
  try {
    if (on) window.localStorage.setItem(PREF_KEY, "on");
    else window.localStorage.removeItem(PREF_KEY);
  } catch {
    /* storage unavailable: the choice lasts for this visit only */
  }
}

export function notifyState(): NotifyState {
  if (!supported()) return "unsupported";
  if (Notification.permission === "denied") return "blocked";
  return Notification.permission === "granted" && readPref() ? "on" : "off";
}

/** Turn notifications on (asking the browser if needed) or off. Resolves to the new state. */
export async function setNotify(on: boolean): Promise<NotifyState> {
  if (!supported()) return "unsupported";
  if (!on) {
    writePref(false);
    return notifyState();
  }
  let permission = Notification.permission;
  if (permission === "default") {
    try {
      permission = await Notification.requestPermission();
    } catch {
      permission = Notification.permission;
    }
  }
  writePref(permission === "granted");
  return notifyState();
}

/** Show a desktop notification if the user asked for them. Clicking it brings the tab back. */
export function sendNotification(title: string, body: string, tag: string, onClick?: () => void) {
  if (notifyState() !== "on") return;
  try {
    const n = new Notification(title, { body, tag, icon: "/favicon.svg" });
    n.onclick = () => {
      window.focus();
      onClick?.();
      n.close();
    };
  } catch {
    /* some browsers only allow notifications from a service worker: the tab title still changes */
  }
}

/** The notification choice as React state, with a setter that asks the browser when needed. */
export function useNotifyPreference(): [NotifyState, (on: boolean) => void] {
  const [state, setState] = useState<NotifyState>(() => notifyState());
  const change = (on: boolean) => {
    void setNotify(on).then(setState);
  };
  return [state, change];
}

/** Keeps the browser tab title in step with what the page is doing. */
export function useTabTitle(title: string) {
  useEffect(() => {
    document.title = title;
  }, [title]);
}

/** Counts up from a server timestamp, once a second. Null when there is nothing sensible to show. */
export function useElapsed(startedAt: string | null | undefined): number | null {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!startedAt) return;
    setNow(Date.now());
    const id = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [startedAt]);
  if (!startedAt) return null;
  const started = Date.parse(startedAt);
  if (Number.isNaN(started)) return null;
  const seconds = (now - started) / 1000;
  // A clock that disagrees with the server by this much says nothing useful.
  if (seconds < -30 || seconds > 6 * 3600) return null;
  return Math.max(0, seconds);
}
