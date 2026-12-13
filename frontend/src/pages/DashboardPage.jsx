import { useEffect, useState } from 'react'
import { Activity, ArrowRight, CheckCircle2, Globe2, Percent, ShieldAlert } from 'lucide-react'
import { StatCard } from '../components/StatCard'
import { PredictionBadge } from '../components/PredictionBadge'
import { LanguageDistributionChart } from '../charts/ToxicityCharts'
import { extractApiError, toxiguardApi } from '../services/api'

export function DashboardPage({ onNavigate, onExplainText }) {
  const [analytics, setAnalytics] = useState(null)
  const [recent, setRecent] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  useEffect(() => {
    let active = true
    async function load() {
      setLoading(true)
      setError(null)
      try {
        const [analyticsRes, historyRes] = await Promise.all([
          toxiguardApi.getAnalytics(),
          toxiguardApi.getHistory({ limit: 6 }),
        ])
        if (!active) return
        setAnalytics(analyticsRes)
        setRecent(historyRes.items || [])
      } catch (err) {
        if (!active) return
        setError(extractApiError(err))
      } finally {
        if (active) setLoading(false)
      }
    }
    load()
    return () => {
      active = false
    }
  }, [])

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            Overview Dashboard
          </h2>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Real-time multilingual toxicity monitoring across English, Hindi, Kannada, Romanized, and Code-Mixed comments.
          </p>
        </div>
        <button
          type="button"
          onClick={() => onNavigate('analyzer')}
          className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-700"
        >
          Analyze Comment <ArrowRight className="h-4 w-4" />
        </button>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800 dark:border-rose-900/50 dark:bg-rose-950/40 dark:text-rose-200">
          {error.message}
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          title="Total Analyzed"
          value={loading ? '...' : analytics?.total_predictions ?? 0}
          subtitle="Stored moderation checks"
          icon={Activity}
          accent="indigo"
        />
        <StatCard
          title="Toxic Comments"
          value={loading ? '...' : analytics?.toxic_predictions ?? 0}
          subtitle="Flagged by unified XLM-R"
          icon={ShieldAlert}
          accent="rose"
        />
        <StatCard
          title="Non-Toxic Comments"
          value={loading ? '...' : analytics?.non_toxic_predictions ?? 0}
          subtitle="Cleared as safe"
          icon={CheckCircle2}
          accent="emerald"
        />
        <StatCard
          title="Toxic Detection Rate"
          value={loading ? '...' : `${analytics?.detection_rate ?? 0}%`}
          subtitle={`${analytics?.language_distribution?.length ?? 0} languages observed`}
          icon={Percent}
          accent="amber"
        />
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-5">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900 lg:col-span-2">
          <div className="mb-4 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
              Language-Wise Statistics
            </h3>
            <Globe2 className="h-4 w-4 text-slate-400" />
          </div>
          <LanguageDistributionChart data={analytics?.language_distribution || []} />
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900 lg:col-span-3">
          <div className="mb-4 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
              Recent Prediction History
            </h3>
            <button
              type="button"
              onClick={() => onNavigate('history')}
              className="text-xs font-semibold text-indigo-600 hover:text-indigo-700 dark:text-indigo-400"
            >
              View All
            </button>
          </div>

          {recent.length === 0 ? (
            <div className="flex h-64 items-center justify-center rounded-xl border border-dashed border-slate-200 text-sm text-slate-500 dark:border-slate-800 dark:text-slate-400">
              No comments analyzed yet. Use Comment Analyzer to run your first prediction.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead>
                  <tr className="border-b border-slate-200 text-xs uppercase text-slate-500 dark:border-slate-800 dark:text-slate-400">
                    <th className="pb-2.5 pr-4 font-semibold">Comment</th>
                    <th className="pb-2.5 pr-4 font-semibold">Language</th>
                    <th className="pb-2.5 pr-4 font-semibold">Result</th>
                    <th className="pb-2.5 text-right font-semibold">Confidence</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                  {recent.map((row) => (
                    <tr key={row.id} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/40">
                      <td className="max-w-xs truncate py-3 pr-4 font-medium text-slate-800 dark:text-slate-200">
                        <button
                          type="button"
                          onClick={() => onExplainText(row.input_text, row.detected_language)}
                          className="text-left hover:text-indigo-600 dark:hover:text-indigo-400"
                          title="Inspect with Explainable AI"
                        >
                          {row.input_text}
                        </button>
                      </td>
                      <td className="whitespace-nowrap py-3 pr-4 text-xs text-slate-500 dark:text-slate-400">
                        {row.detected_language}
                      </td>
                      <td className="whitespace-nowrap py-3 pr-4">
                        <PredictionBadge label={row.predicted_label} />
                      </td>
                      <td className="whitespace-nowrap py-3 text-right font-mono text-xs text-slate-600 dark:text-slate-300">
                        {(row.confidence * 100).toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
