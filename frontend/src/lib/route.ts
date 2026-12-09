import { useCallback, useEffect, useState } from "react";

export type StepKey = "pay" | "voice" | "script" | "compare";

export type Route =
  | { name: "home" }
  | { name: "new" }
  | { name: "projects" }
  | { name: "project"; id: string; step?: StepKey };

const STEPS: StepKey[] = ["pay", "voice", "script", "compare"];

export function parseRoute(hash: string): Route {
  const parts = hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  if (parts[0] === "new") return { name: "new" };
  if (parts[0] === "projects") return { name: "projects" };
  if (parts[0] === "p" && parts[1]) {
    const step = STEPS.find((s) => s === parts[2]);
    return { name: "project", id: decodeURIComponent(parts[1]), step };
  }
  return { name: "home" };
}

export function routeHash(route: Route): string {
  switch (route.name) {
    case "new":
      return "#/new";
    case "projects":
      return "#/projects";
    case "project":
      return `#/p/${encodeURIComponent(route.id)}${route.step ? `/${route.step}` : ""}`;
    default:
      return "#/";
  }
}

/** The address bar is the source of truth, so refresh and back both keep your place. */
export function useRoute(): [Route, (route: Route, opts?: { replace?: boolean }) => void] {
  const [route, setRoute] = useState<Route>(() => parseRoute(window.location.hash));

  useEffect(() => {
    const onChange = () => setRoute(parseRoute(window.location.hash));
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);

  const navigate = useCallback((next: Route, opts?: { replace?: boolean }) => {
    const hash = routeHash(next);
    if (hash === window.location.hash) return;
    if (opts?.replace) {
      window.history.replaceState(null, "", `${window.location.pathname}${window.location.search}${hash}`);
      setRoute(parseRoute(hash));
    } else {
      window.location.hash = hash;
    }
    window.scrollTo({ top: 0 });
  }, []);

  return [route, navigate];
}
