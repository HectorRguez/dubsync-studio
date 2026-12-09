/** A frame of film with a two-line subtitle: the original, and the dubbed line under it. */
export function LogoMark({ size = 28 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true" className="shrink-0">
      <rect x="1" y="3" width="30" height="26" rx="7" fill="#6366f1" />
      <rect x="7" y="15" width="12" height="3" rx="1.5" fill="#fff" opacity=".5" />
      <rect x="7" y="20.5" width="18" height="3.5" rx="1.75" fill="#fff" />
    </svg>
  );
}

export function Wordmark({ size = 28 }: { size?: number }) {
  return (
    <span className="inline-flex items-center gap-2.5">
      <LogoMark size={size} />
      <span
        className="text-fg"
        style={{ fontSize: size * 0.72, fontWeight: 700, letterSpacing: "-0.03em", lineHeight: 1 }}
      >
        DubSync
      </span>
    </span>
  );
}
