export function PredictionBadge({ label }) {
  const isToxic = label === 'toxic'
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-semibold ${
        isToxic
          ? 'bg-rose-100 text-rose-800 dark:bg-rose-950/80 dark:text-rose-300'
          : 'bg-emerald-100 text-emerald-800 dark:bg-emerald-950/80 dark:text-emerald-300'
      }`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${isToxic ? 'bg-rose-500' : 'bg-emerald-500'}`} />
      {isToxic ? 'Toxic' : 'Non-toxic'}
    </span>
  )
}
