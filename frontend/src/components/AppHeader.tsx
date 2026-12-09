import { useEffect, useRef, useState } from "react";
import { Info, LogOut, Plus, RefreshCw } from "lucide-react";
import { formatEur } from "../api";
import type { Route } from "../lib/route";
import { Wordmark } from "./ui/Logo";

interface AppHeaderProps {
  route: Route;
  /** Match the page below when it runs wider than the reading width. */
  wide?: boolean;
  onNavigate: (route: Route) => void;
  projectCount: number;
  attentionCount: number;
  userEmail?: string | null;
  balanceCents: number;
  billingEnabled: boolean;
  onOpenBalance: () => void;
  onOpenStudioInfo: () => void;
  onRefresh: () => void;
  onSignOut?: () => void;
}

export function AppHeader({
  route,
  wide = false,
  onNavigate,
  projectCount,
  attentionCount,
  userEmail,
  balanceCents,
  billingEnabled,
  onOpenBalance,
  onOpenStudioInfo,
  onRefresh,
  onSignOut,
}: AppHeaderProps) {
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!menuOpen) return;
    const onDown = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) setMenuOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMenuOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [menuOpen]);

  const onProjects = route.name === "projects" || route.name === "project";
  const onNew = route.name === "new";
  const initial = (userEmail ?? "").trim().charAt(0).toUpperCase() || "·";

  const navLink = (active: boolean) =>
    `relative inline-flex h-10 items-center gap-2 rounded-key px-3 text-[14.5px] font-semibold transition-colors ${
      active ? "text-fg" : "text-muted hover:bg-tint hover:text-fg"
    }`;

  const nav = (
    <>
      <button
        type="button"
        className={navLink(onProjects)}
        aria-current={onProjects ? "page" : undefined}
        onClick={() => onNavigate({ name: "projects" })}
      >
        Projects
        {attentionCount > 0 ? (
          <span className="chip chip-turn !px-2 !py-0 text-[12px]" title="Projects waiting for you">
            {attentionCount}
          </span>
        ) : (
          projectCount > 0 && <span className="figure text-[12.5px] text-muted">{projectCount}</span>
        )}
        {onProjects && <span className="absolute inset-x-3 -bottom-px h-[3px] rounded-full bg-accent" />}
      </button>
      <button
        type="button"
        className={navLink(onNew)}
        aria-current={onNew ? "page" : undefined}
        onClick={() => onNavigate({ name: "new" })}
      >
        <Plus size={16} aria-hidden="true" />
        New dubbing
        {onNew && <span className="absolute inset-x-3 -bottom-px h-[3px] rounded-full bg-accent" />}
      </button>
    </>
  );

  return (
    <header className="top-0 z-30 bg-canvas/90 backdrop-blur-md md:sticky">
      <div
        className={`mx-auto flex h-16 items-center justify-between gap-3 px-4 sm:px-8 ${
          wide ? "max-w-[1280px]" : "max-w-page"
        }`}
      >
        <div className="flex min-w-0 items-center gap-7">
          <button
            type="button"
            onClick={() => onNavigate({ name: "projects" })}
            className="rounded-key"
            aria-label="DubSync Studio, go to projects"
          >
            <Wordmark size={26} />
          </button>
          <nav className="hidden items-center gap-1 md:flex" aria-label="Main">
            {nav}
          </nav>
        </div>

        <div className="flex items-center gap-2.5">
          {billingEnabled && (
            <button
              type="button"
              onClick={onOpenBalance}
              className="group inline-flex h-10 items-center rounded-key border border-line bg-surface pl-3 pr-1 transition-colors hover:border-line-strong"
              aria-label={`Balance ${formatEur(balanceCents)}. Top up`}
            >
              <span className="figure text-[14px] font-medium">{formatEur(balanceCents)}</span>
              <span className="ml-2.5 inline-flex h-8 items-center rounded-[4px] bg-tint px-2.5 text-[13px] font-semibold transition-colors group-hover:bg-accent">
                Top up
              </span>
            </button>
          )}

          <div className="relative" ref={menuRef}>
            <button
              type="button"
              onClick={() => setMenuOpen((v) => !v)}
              aria-haspopup="menu"
              aria-expanded={menuOpen}
              aria-label="Account menu"
              className="grid h-10 w-10 place-items-center rounded-key border border-line-strong bg-tint text-[15px] font-semibold text-fg transition-colors hover:border-accent-bright hover:bg-well"
            >
              {initial}
            </button>
            {menuOpen && (
              <div
                role="menu"
                className="card absolute right-0 top-12 w-max min-w-[15rem] max-w-[calc(100vw-2rem)] p-1.5"
                style={{ boxShadow: "0 18px 40px -12px #000000cc" }}
              >
                {userEmail && (
                  <p className="truncate border-b border-line px-3 pb-2.5 pt-2 text-[13px] text-muted" title={userEmail}>
                    {userEmail}
                  </p>
                )}
                <button
                  type="button"
                  role="menuitem"
                  className="btn btn-quiet btn-sm mt-1 w-full justify-start !text-fg"
                  onClick={() => {
                    setMenuOpen(false);
                    onRefresh();
                  }}
                >
                  <RefreshCw size={15} aria-hidden="true" />
                  Refresh
                </button>
                <button
                  type="button"
                  role="menuitem"
                  className="btn btn-quiet btn-sm w-full justify-start !text-fg"
                  onClick={() => {
                    setMenuOpen(false);
                    onOpenStudioInfo();
                  }}
                >
                  <Info size={15} aria-hidden="true" />
                  Studio info
                </button>
                {onSignOut && (
                  <button
                    type="button"
                    role="menuitem"
                    className="btn btn-quiet btn-sm w-full justify-start !text-fg"
                    onClick={() => {
                      setMenuOpen(false);
                      onSignOut();
                    }}
                  >
                    <LogOut size={15} aria-hidden="true" />
                    Sign out
                  </button>
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      <nav className="flex items-center gap-1 px-2.5 md:hidden" aria-label="Main">
        {nav}
      </nav>
    </header>
  );
}
