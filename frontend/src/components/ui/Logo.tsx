/** A frame of film with a two-line subtitle: the original, and the dubbed line marked up. */
export function LogoMark({ size = 28 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true" className="shrink-0">
      <rect x="1" y="3" width="30" height="26" rx="6" fill="#191713" />
      <rect x="7" y="15" width="12" height="3" rx="1.5" fill="#f6f4ee" opacity=".55" />
      <rect x="7" y="20.5" width="18" height="3.5" rx="1.75" fill="#ffd84a" />
    </svg>
  );
}

export function Wordmark({ size = 28, onDark = false }: { size?: number; onDark?: boolean }) {
  return (
    <span className="inline-flex items-center gap-2.5">
      {onDark ? (
        <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true" className="shrink-0">
          <rect x="1" y="3" width="30" height="26" rx="6" fill="#f6f4ee" />
          <rect x="7" y="15" width="12" height="3" rx="1.5" fill="#191713" opacity=".4" />
          <rect x="7" y="20.5" width="18" height="3.5" rx="1.75" fill="#d9a900" />
        </svg>
      ) : (
        <LogoMark size={size} />
      )}
      <span
        className={`font-serif ${onDark ? "text-screen-text" : "text-ink"}`}
        style={{
          fontSize: size * 0.82,
          fontWeight: 600,
          letterSpacing: "-0.025em",
          lineHeight: 1,
          fontVariationSettings: '"opsz" 36',
        }}
      >
        DubSync
      </span>
    </span>
  );
}
