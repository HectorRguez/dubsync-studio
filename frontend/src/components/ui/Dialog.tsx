import { useEffect, useId, useRef, type ReactNode } from "react";
import { X } from "lucide-react";

interface DialogProps {
  open: boolean;
  onClose: () => void;
  title: string;
  children: ReactNode;
  wide?: boolean;
  /** Keep the dialog up while something is in flight. */
  locked?: boolean;
}

/** A native modal: the browser handles focus, Escape and the backdrop. */
export function Dialog({ open, onClose, title, children, wide = false, locked = false }: DialogProps) {
  const ref = useRef<HTMLDialogElement | null>(null);
  const titleId = useId();

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    if (open && !el.open) el.showModal();
    if (!open && el.open) el.close();
  }, [open]);

  const requestClose = () => {
    if (!locked) onClose();
  };

  return (
    <dialog
      ref={ref}
      className={wide ? "dialog dialog-wide" : "dialog"}
      aria-labelledby={titleId}
      onCancel={(e) => {
        e.preventDefault();
        requestClose();
      }}
      onClose={() => {
        if (open) onClose();
      }}
      onMouseDown={(e) => {
        if (e.target === ref.current) requestClose();
      }}
    >
      {open && (
        <div className="relative p-6 pt-9 sm:p-8 sm:pt-10">
          <button
            type="button"
            className="btn btn-quiet btn-icon absolute right-2.5 top-2.5"
            aria-label="Close"
            onClick={requestClose}
          >
            <X size={18} aria-hidden="true" />
          </button>
          <h2 id={titleId} className="dialog-title pr-8">
            {title}
          </h2>
          {children}
        </div>
      )}
    </dialog>
  );
}

interface ConfirmDialogProps {
  open: boolean;
  title: string;
  body: ReactNode;
  confirmLabel: string;
  cancelLabel?: string;
  danger?: boolean;
  busy?: boolean;
  onConfirm: () => void;
  onClose: () => void;
}

/** One question, two answers. The safe answer is the quiet one on the left. */
export function ConfirmDialog({
  open,
  title,
  body,
  confirmLabel,
  cancelLabel = "Cancel",
  danger = false,
  busy = false,
  onConfirm,
  onClose,
}: ConfirmDialogProps) {
  return (
    <Dialog open={open} onClose={onClose} title={title} locked={busy}>
      <div className="mt-3 text-[15px] text-muted">{body}</div>
      <div className="mt-7 flex flex-wrap justify-end gap-2.5">
        <button type="button" className="btn btn-secondary" onClick={onClose} disabled={busy}>
          {cancelLabel}
        </button>
        <button
          type="button"
          className="btn btn-primary"
          style={danger ? { background: "#b3261e", boxShadow: "0 3px 0 #7d1711" } : undefined}
          onClick={onConfirm}
          disabled={busy}
        >
          {confirmLabel}
        </button>
      </div>
    </Dialog>
  );
}
