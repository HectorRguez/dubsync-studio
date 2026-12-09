import { useLayoutEffect, useRef, type ReactNode, type TextareaHTMLAttributes } from "react";
import { LoaderCircle } from "lucide-react";

export function Spinner({ size = 16, className = "" }: { size?: number; className?: string }) {
  return <LoaderCircle size={size} className={`spin ${className}`} aria-hidden="true" />;
}

interface SwitchRowProps {
  label: string;
  hint?: ReactNode;
  checked: boolean;
  disabled?: boolean;
  onChange: (checked: boolean) => void;
}

/** A setting you turn on or off, with one line saying what it does. */
export function SwitchRow({ label, hint, checked, disabled = false, onChange }: SwitchRowProps) {
  return (
    <label
      className={`flex items-start justify-between gap-5 py-3.5 ${
        disabled ? "opacity-60" : "cursor-pointer"
      }`}
    >
      <span className="min-w-0">
        <span className="block text-[14.5px] font-semibold">{label}</span>
        {hint && <span className="mt-0.5 block text-[13.5px] text-muted">{hint}</span>}
      </span>
      <span className="switch mt-0.5">
        <input
          type="checkbox"
          role="switch"
          checked={checked}
          disabled={disabled}
          onChange={(e) => onChange(e.target.checked)}
        />
        <span aria-hidden="true" />
      </span>
    </label>
  );
}

/** A textarea that is exactly as tall as what is written in it. */
export function AutoTextarea(props: TextareaHTMLAttributes<HTMLTextAreaElement>) {
  const ref = useRef<HTMLTextAreaElement | null>(null);
  const { value } = props;

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const fit = () => {
      el.style.height = "auto";
      el.style.height = `${el.scrollHeight + 2}px`;
    };
    fit();
    const observer = new ResizeObserver(() => fit());
    if (el.parentElement) observer.observe(el.parentElement);
    return () => observer.disconnect();
  }, [value]);

  return <textarea ref={ref} rows={1} {...props} />;
}
