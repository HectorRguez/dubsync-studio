import { formatEur } from "../api";
import type { ConfigDefaultsResponse, HealthResponse, PricingModelInfo } from "../types";
import { Dialog } from "./ui/Dialog";

interface StudioInfoDialogProps {
  open: boolean;
  onClose: () => void;
  health: HealthResponse | null;
  backendError: string | null;
  defaults: ConfigDefaultsResponse | null;
  pricing: PricingModelInfo;
  billingEnabled: boolean;
}

/** Everything about the machinery, kept out of the way for whoever wants it. */
export function StudioInfoDialog({
  open,
  onClose,
  health,
  backendError,
  defaults,
  pricing,
  billingEnabled,
}: StudioInfoDialogProps) {
  const isCloud = health?.storage_backend === "gcp";
  const hardware = !health
    ? "Unknown"
    : isCloud
      ? "Cloud GPU, started on demand"
      : health.cuda_available
        ? health.gpu_name || "Local GPU"
        : "Local CPU";

  return (
    <Dialog open={open} onClose={onClose} title="Studio info" wide>
      <dl className="slip mt-5">
        <div>
          <dt>Connection</dt>
          <dd className={backendError ? "!text-danger" : "!text-good"}>
            {backendError ? "Offline" : health ? "Online" : "Connecting"}
          </dd>
        </div>
        {health && (
          <>
            <div>
              <dt>Version</dt>
              <dd className="figure">{health.version}</dd>
            </div>
            <div>
              <dt>Storage</dt>
              <dd>{isCloud ? "Cloud" : "This machine"}</dd>
            </div>
            <div>
              <dt>Render hardware</dt>
              <dd>{hardware}</dd>
            </div>
          </>
        )}
        {billingEnabled && (
          <div>
            <dt>Price</dt>
            <dd className="figure">{formatEur(pricing.price_per_minute_cents)} / min</dd>
          </div>
        )}
        {(health?.mock_pipeline ?? defaults?.mock_pipeline) && (
          <div>
            <dt>Practice mode</dt>
            <dd>On, results are placeholders</dd>
          </div>
        )}
      </dl>

      {backendError && (
        <p className="notice notice-error mt-4" role="alert">
          {backendError}
        </p>
      )}

      {defaults?.stack && defaults.stack.length > 0 && (
        <>
          <h3 className="mb-2 mt-7 text-[13px] font-semibold">Engines</h3>
          <ol className="divide-y divide-line rounded-key border border-line">
            {defaults.stack.map((item, idx) => (
              <li key={item.stage} className="flex gap-3.5 px-4 py-3">
                <span className="figure pt-0.5 text-[13px] text-muted">{idx + 1}</span>
                <div className="min-w-0">
                  <p className="text-[14px] font-semibold">{item.name}</p>
                  <p className="text-[13px] text-muted">{item.model}</p>
                  <p className="figure mt-0.5 text-[12px] text-muted">{item.license}</p>
                </div>
              </li>
            ))}
          </ol>
        </>
      )}
    </Dialog>
  );
}
