import { AlertTriangle, CheckCircle2, RefreshCw } from 'lucide-react'

export function StatusBanner({ health, healthError, onRetry }) {
  if (healthError) {
    return (
      <div className="mb-6 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-900 dark:border-rose-900/50 dark:bg-rose-950/40 dark:text-rose-200">
        <div className="flex items-center gap-2.5">
          <AlertTriangle className="h-4 w-4 shrink-0 text-rose-600 dark:text-rose-400" />
          <span>{healthError.message}</span>
        </div>
        <button
          type="button"
          onClick={onRetry}
          className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-rose-700"
        >
          <RefreshCw className="h-3.5 w-3.5" /> Retry
        </button>
      </div>
    )
  }

  if (health && !health.model_ready) {
    return (
      <div className="mb-6 rounded-2xl border border-amber-200 bg-amber-50 px-4 py-3.5 text-sm text-amber-900 dark:border-amber-900/60 dark:bg-amber-950/40 dark:text-amber-200">
        <div className="flex items-start gap-3">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
          <div className="space-y-1">
            <p className="font-semibold">Trained XLM-RoBERTa Model Checkpoint Not Loaded</p>
            <p className="text-xs leading-relaxed opacity-90">
              {health.message} History and Analytics remain fully functional. No mock predictions will be generated.
            </p>
          </div>
        </div>
      </div>
    )
  }

  if (health?.model_ready) {
    return (
      <div className="mb-6 flex items-center justify-between rounded-2xl border border-emerald-200 bg-emerald-50/70 px-4 py-2.5 text-xs text-emerald-900 dark:border-emerald-900/50 dark:bg-emerald-950/30 dark:text-emerald-200">
        <div className="flex items-center gap-2">
          <CheckCircle2 className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
          <span>
            Unified model <strong className="font-semibold">{health.model_name}</strong> loaded on{' '}
            <code className="font-mono">{health.device}</code>.
          </span>
        </div>
      </div>
    )
  }

  return null
}
