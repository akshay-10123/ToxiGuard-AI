import { useCallback, useEffect, useState } from 'react'
import { Search, Sparkles, Trash2 } from 'lucide-react'
import { PredictionBadge } from '../components/PredictionBadge'
import { extractApiError, toxiguardApi } from '../services/api'

const FILTER_LANGUAGES = [
  'all',
  'English',
  'Hindi',
  'Kannada',
  'Roman Hindi',
  'Roman Kannada',
  'Hindi-English Code-Mixed',
  'Kannada-English Code-Mixed',
  'Uncertain',
]

export function HistoryPage({ onExplainText }) {
  const [items, setItems] = useState([])
  const [total, setTotal] = useState(0)
  const [search, setSearch] = useState('')
  const [language, setLanguage] = useState('all')
  const [prediction, setPrediction] = useState('all')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  const loadHistory = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const res = await toxiguardApi.getHistory({ search, language, prediction, limit: 100 })
      setItems(res.items || [])
      setTotal(res.total || 0)
    } catch (err) {
      setError(extractApiError(err))
    } finally {
      setLoading(false)
    }
  }, [search, language, prediction])

  useEffect(() => {
    const timer = setTimeout(loadHistory, 200)
    return () => clearTimeout(timer)
  }, [loadHistory])

  async function handleDelete(id) {
    try {
      await toxiguardApi.deleteHistoryItem(id)
      setItems((prev) => prev.filter((item) => item.id !== id))
      setTotal((prev) => Math.max(0, prev - 1))
    } catch (err) {
      setError(extractApiError(err))
    }
  }

  async function handleClearAll() {
    if (!window.confirm('Delete all stored prediction history from SQLite?')) return
    try {
      await toxiguardApi.clearHistory()
      setItems([])
      setTotal(0)
    } catch (err) {
      setError(extractApiError(err))
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            Prediction History
          </h2>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Search, filter, inspect, or delete stored moderation records ({total} matching).
          </p>
        </div>

        {total > 0 && (
          <button
            type="button"
            onClick={handleClearAll}
            className="inline-flex items-center gap-1.5 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2 text-xs font-semibold text-rose-700 hover:bg-rose-100 dark:border-rose-900/50 dark:bg-rose-950/40 dark:text-rose-300"
          >
            <Trash2 className="h-3.5 w-3.5" /> Clear All History
          </button>
        )}
      </div>

      <div className="grid grid-cols-1 gap-3 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900 md:grid-cols-3">
        <div className="relative">
          <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search comment text..."
            className="w-full rounded-xl border border-slate-300 bg-slate-50 py-2 pl-9 pr-3 text-sm outline-none focus:border-indigo-500 dark:border-slate-700 dark:bg-slate-950"
          />
        </div>

        <select
          value={language}
          onChange={(e) => setLanguage(e.target.value)}
          aria-label="Filter by language"
          className="rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 text-sm outline-none focus:border-indigo-500 dark:border-slate-700 dark:bg-slate-950"
        >
          {FILTER_LANGUAGES.map((lang) => (
            <option key={lang} value={lang}>
              {lang === 'all' ? 'All Languages' : lang}
            </option>
          ))}
        </select>

        <select
          value={prediction}
          onChange={(e) => setPrediction(e.target.value)}
          aria-label="Filter by prediction"
          className="rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 text-sm outline-none focus:border-indigo-500 dark:border-slate-700 dark:bg-slate-950"
        >
          <option value="all">All Predictions</option>
          <option value="toxic">Toxic Only</option>
          <option value="non_toxic">Non-toxic Only</option>
        </select>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800 dark:border-rose-900/50 dark:bg-rose-950/40 dark:text-rose-200">
          {error.message}
        </div>
      )}

      <div className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
        {loading ? (
          <div className="p-8 text-center text-sm text-slate-500">Loading history...</div>
        ) : items.length === 0 ? (
          <div className="p-10 text-center text-sm text-slate-500 dark:text-slate-400">
            No matching prediction records found.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 bg-slate-50 text-xs uppercase text-slate-500 dark:border-slate-800 dark:bg-slate-950 dark:text-slate-400">
                <tr>
                  <th className="px-4 py-3 font-semibold">Comment</th>
                  <th className="px-4 py-3 font-semibold">Language</th>
                  <th className="px-4 py-3 font-semibold">Prediction</th>
                  <th className="px-4 py-3 font-semibold">Confidence</th>
                  <th className="px-4 py-3 font-semibold">Timestamp</th>
                  <th className="px-4 py-3 text-right font-semibold">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {items.map((row) => (
                  <tr key={row.id} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/40">
                    <td className="max-w-md px-4 py-3 font-medium text-slate-800 dark:text-slate-200">
                      <p className="line-clamp-2">{row.input_text}</p>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 text-xs text-slate-500 dark:text-slate-400">
                      {row.detected_language}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3">
                      <PredictionBadge label={row.predicted_label} />
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 font-mono text-xs">
                      {(row.confidence * 100).toFixed(1)}%
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 text-xs text-slate-500 dark:text-slate-400">
                      {row.created_at ? new Date(row.created_at).toLocaleString() : '—'}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 text-right">
                      <div className="inline-flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => onExplainText(row.input_text, row.detected_language)}
                          title="Explain this comment"
                          className="rounded-lg p-1.5 text-indigo-600 hover:bg-indigo-50 dark:text-indigo-400 dark:hover:bg-indigo-950/60"
                        >
                          <Sparkles className="h-4 w-4" />
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDelete(row.id)}
                          title="Delete record"
                          className="rounded-lg p-1.5 text-rose-600 hover:bg-rose-50 dark:text-rose-400 dark:hover:bg-rose-950/60"
                        >
                          <Trash2 className="h-4 w-4" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
